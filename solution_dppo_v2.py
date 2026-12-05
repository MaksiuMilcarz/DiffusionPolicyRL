"""Variant E: High-Cadence Distributional-Critic DPPO v2 (solution_dppo_v2.py).

Upgrades solution_dppo_plus.py using Iter 02 & Iter 04 findings:
1. Exact-Expectation Distributional C51 ValueFunction (51 atoms on [0.0, 1.0], two-hot cross-entropy loss)
   replacing Huber loss so value estimates accurately reflect bimodal crash risk.
2. 2x higher actor update cadence: n_envs=128, n_chunks=8 (1024 chunks/iter) -> ~2x more policy updates per minute
   while keeping large-batch rollout efficiency.
3. Stronger speed breakout: actor_lr 4e-4 -> 2.5e-5, clip 0.20 -> 0.05, target_kl=0.06, min_std 0.20 -> 0.02,
   ft_steps=7 (freeze_early=False, shared network) with gentle denoising discount.
4. Exact Y-flip augmented scenes + critic, Polyak EMA + leak-free train-split checkpoint selection.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    ARENA,
    CHUNK_DIM,
    GAMMA,
    K,
    N_OBSTACLES,
    OBS_DIM,
    ChunkRunner,
    FrozenEarly,
    evaluate,
    featurize,
    gaussian_logprob,
    load_policy,
    load_scenes,
    save_policy,
    step_mean,
    step_std,
)

ENABLE_EXTENDED_ANALYSIS = False


class Config:
    budget_minutes = 30.0
    gamma = 0.99
    gae_lambda = 0.95
    n_envs = 128
    n_chunks = 8            # 1024 chunks/iter -> 2x faster policy update cadence!
    epochs = 4
    minibatch = 2048
    actor_lr = 4.0e-4
    actor_lr_end = 2.5e-5
    critic_lr = 2.0e-3
    critic_lr_end = 3.0e-4
    critic_warmup = 6
    clip_start = 0.20
    clip_end = 0.05
    target_kl = 0.06
    min_std_start = 0.20
    min_std_end = 0.02
    ft_steps = 7
    freeze_early = False
    denoise_gamma = 0.96
    n_atoms = 51
    use_y_flip_scenes = True
    use_y_flip_critic = True
    ema_decay = 0.99
    eval_every_minutes = 2.0
    num_threads = 4
    seed = 0


def flip_y_scenes(scenes):
    out = {}
    for key in ["start", "goal", "centers", "radii"]:
        arr = scenes[key]
        flipped = arr.copy()
        if key in ("start", "goal"):
            flipped[:, 1] = ARENA - flipped[:, 1]
        elif key == "centers":
            flipped[:, :, 1] = ARENA - flipped[:, :, 1]
        out[key] = np.concatenate([arr, flipped], axis=0)
    return out


def flip_y_obs(obs):
    f = obs.clone()
    f[:, 1] = ARENA - f[:, 1]
    f[:, 3] = -f[:, 3]
    f[:, 5] = ARENA - f[:, 5]
    f[:, 7] = ARENA - f[:, 7]
    f[:, 10] = ARENA - f[:, 10]
    return f


def critic_features(obs):
    base = featurize(obs)
    p, v, g = obs[:, 0:2], obs[:, 2:4], obs[:, 4:6]
    ob = obs[:, 6:].reshape(-1, N_OBSTACLES, 3)
    centers, radii = ob[..., :2], ob[..., 2]

    dg = g - p
    dist_g = torch.linalg.norm(dg, dim=-1, keepdim=True).clamp_min(1e-6)
    u_g = dg / dist_g
    u_g_perp = torch.stack([-u_g[:, 1], u_g[:, 0]], dim=-1)

    v_norm = v / 3.0
    speed = torch.linalg.norm(v_norm, dim=-1, keepdim=True)
    v_para = (v_norm * u_g).sum(dim=-1, keepdim=True)
    v_perp = (v_norm * u_g_perp).sum(dim=-1, keepdim=True)

    rel_c = centers - p[:, None, :]
    d_c = torch.linalg.norm(rel_c, dim=-1).clamp_min(1e-6)
    clr = (d_c - radii) / 5.0
    u_c = rel_c / d_c[..., None]
    closing = (v_norm[:, None, :] * u_c).sum(dim=-1)
    c_long = (rel_c * u_g[:, None, :]).sum(dim=-1) / 5.0
    c_lat = (rel_c * u_g_perp[:, None, :]).sum(dim=-1) / 5.0
    walls = torch.cat([p, ARENA - p], dim=-1) / 5.0
    return torch.cat([base, dist_g / 10.0, speed, v_para, v_perp, clr, closing, c_long, c_lat, walls], dim=-1)


class ValueFunction(nn.Module):
    """Distributional Two-Hot C51 Value Function on [0.0, 1.0] (exact expectation, zero Huber bias)."""

    def __init__(self, hidden=256, n_atoms=51):
        super().__init__()
        self.n_atoms = n_atoms
        self.register_buffer("atoms", torch.linspace(0.0, 1.0, n_atoms))
        in_dim = OBS_DIM + 16
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_atoms),
        )

    def logits(self, obs):
        return self.net(critic_features(obs))

    def forward(self, obs):
        probs = F.softmax(self.logits(obs), dim=-1)
        return (probs * self.atoms[None, :]).sum(dim=-1)

    def two_hot_loss(self, obs, targets):
        t = targets.clamp(0.0, 1.0)
        delta = 1.0 / (self.n_atoms - 1)
        b = t / delta
        l = b.floor().long().clamp(0, self.n_atoms - 1)
        u = b.ceil().long().clamp(0, self.n_atoms - 1)
        eq = (l == u).float()
        w_l = u.float() - b + eq
        w_u = b - l.float()
        log_p = F.log_softmax(self.logits(obs), dim=-1)
        ar = torch.arange(len(t), device=obs.device)
        return -(w_l * log_p[ar, l] + w_u * log_p[ar, u]).mean()


def sample_with_chain(model, obs, min_std, generator=None):
    B = obs.shape[0]
    dev = obs.device
    x = torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    chain = [x]
    logps = []
    for j in range(K):
        k = torch.full((B,), K - 1 - j, dtype=torch.long, device=dev)
        mean = step_mean(model, x, k, obs)
        std = step_std(k, min_std)
        x_next = mean + std[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
        logps.append(gaussian_logprob(x_next, mean, std))
        chain.append(x_next)
        x = x_next
    return torch.stack(chain, dim=1), torch.stack(logps, dim=1)


def compute_gae(rewards, values, next_values, discounts, terminated, dones, lam):
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float64)
    gae = np.zeros(N, dtype=np.float64)
    not_term = 1.0 - np.asarray(terminated, dtype=np.float64)
    not_done = 1.0 - np.asarray(dones, dtype=np.float64)
    for t in reversed(range(T)):
        delta = rewards[t] + discounts[t] * not_term[t] * next_values[t] - values[t]
        gae = delta + discounts[t] * lam * not_done[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def ppo_loss(model, obs, x_in, x_out, j, old_logp, adv, clip, min_std, step_weights=None):
    k = (K - 1 - j).to(dtype=torch.long, device=obs.device)
    mean = step_mean(model, x_in, k, obs)
    std = step_std(k, min_std)
    logp = gaussian_logprob(x_out, mean, std)
    log_ratio = (logp - old_logp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    obj = torch.minimum(surr1, surr2)
    if step_weights is not None:
        loss = -(obj * step_weights).sum() / step_weights.sum().clamp_min(1e-8)
    else:
        loss = -obj.mean()
    return loss, ratio


def _cos_interp(start, end, frac):
    frac = max(0.0, min(1.0, float(frac)))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def _update_ema(ema_model, model, decay):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def fine_tune(model, scenes, local_scenes, cfg=Config):
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_scenes = flip_y_scenes(scenes) if cfg.use_y_flip_scenes else scenes
    if cfg.freeze_early and cfg.ft_steps < K:
        model = FrozenEarly(copy.deepcopy(model), model, cfg.ft_steps)
    ema_model = copy.deepcopy(model).eval()
    best_model = copy.deepcopy(model).eval()
    best_train_score = -1.0

    runner = ChunkRunner(cfg.n_envs, train_scenes, cfg.gamma, seed=cfg.seed + 1)
    critic = ValueFunction(n_atoms=cfg.n_atoms)
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)
    chain_steps = np.arange(K - cfg.ft_steps, K)
    w_table = torch.tensor([cfg.denoise_gamma ** (K - 1 - jj) for jj in range(K)], dtype=torch.float32)

    budget_s = cfg.budget_minutes * 60.0
    t_start = time.time()
    t_eval = 0.0
    last_eval = time.time()
    last_ckpt = time.time()
    it = 0

    T, N = cfg.n_chunks, cfg.n_envs
    B = T * N
    pairs_b = np.repeat(np.arange(B), len(chain_steps))
    pairs_j = np.tile(chain_steps, B)
    n_pairs = len(pairs_b)

    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / max(budget_s, 1e-6))
        it += 1

        cur_min_std = _cos_interp(cfg.min_std_start, cfg.min_std_end, frac)
        cur_clip = _cos_interp(cfg.clip_start, cfg.clip_end, frac)
        cur_actor_lr = _cos_interp(cfg.actor_lr, cfg.actor_lr_end, frac)
        cur_critic_lr = _cos_interp(cfg.critic_lr, cfg.critic_lr_end, frac)
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_critic_lr

        # ---------------- rollout ----------------
        obs_b = np.zeros((T, N, OBS_DIM), np.float32)
        nobs_b = np.zeros_like(obs_b)
        chain_b = torch.zeros(T, N, K + 1, CHUNK_DIM)
        logp_b = torch.zeros(T, N, K)
        rew, disc, term, done = (np.zeros((T, N)) for _ in range(4))
        model.eval()
        critic.eval()
        with torch.inference_mode():
            for t in range(T):
                chain, logp = sample_with_chain(model, torch.as_tensor(runner.obs), cur_min_std, gen)
                actions = chain[:, -1].clamp(-1.0, 1.0).reshape(N, -1, 2)
                tr = runner.step(actions.numpy())
                obs_b[t], nobs_b[t] = tr["obs"], tr["next_obs"]
                chain_b[t], logp_b[t] = chain, logp
                rew[t], disc[t], term[t], done[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]
            v = critic(torch.as_tensor(obs_b.reshape(B, -1))).numpy().reshape(T, N)
            nv = critic(torch.as_tensor(nobs_b.reshape(B, -1))).numpy().reshape(T, N)

        adv, ret = compute_gae(rew, v, nv, disc, term, done, cfg.gae_lambda)
        model.train()
        critic.train()

        obs_t = torch.as_tensor(obs_b.reshape(B, -1))
        chain_t = chain_b.reshape(B, K + 1, CHUNK_DIM)
        logp_t = logp_b.reshape(B, K)
        adv_t = torch.as_tensor(adv.reshape(B), dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(ret.reshape(B), dtype=torch.float32)

        # ---------------- C51 value function ----------------
        if cfg.use_y_flip_critic:
            obs_c = torch.cat([obs_t, flip_y_obs(obs_t)], dim=0)
            ret_c = torch.cat([ret_t, ret_t], dim=0)
        else:
            obs_c, ret_c = obs_t, ret_t
        Bc = obs_c.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(Bc)
            for s in range(0, Bc, 512):
                idx = perm[s:s + 512]
                loss_c = critic.two_hot_loss(obs_c[idx], ret_c[idx])
                opt_critic.zero_grad(set_to_none=True)
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_critic.step()

        # ---------------- actor ----------------
        if it > cfg.critic_warmup:
            stop_actor = False
            for _ in range(cfg.epochs):
                perm = np.random.permutation(n_pairs)
                kl_sum = 0.0
                kl_cnt = 0
                for s in range(0, n_pairs, cfg.minibatch):
                    sel = perm[s:s + cfg.minibatch]
                    b = torch.as_tensor(pairs_b[sel])
                    j = torch.as_tensor(pairs_j[sel])
                    w = w_table[j]
                    loss, ratio = ppo_loss(
                        model, obs_t[b], chain_t[b, j], chain_t[b, j + 1], j,
                        logp_t[b, j], adv_t[b], cur_clip, cur_min_std, step_weights=w,
                    )
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - torch.log(ratio.clamp_min(1e-8))).mean().item()
                    if cfg.target_kl > 0 and approx_kl > 1.5 * cfg.target_kl:
                        stop_actor = True
                        break
                    opt_actor.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_actor.step()
                    kl_sum += approx_kl
                    kl_cnt += 1
                if stop_actor or (cfg.target_kl > 0 and kl_cnt > 0 and (kl_sum / kl_cnt) > cfg.target_kl):
                    break
            _update_ema(ema_model, model, cfg.ema_decay)

        # ---------------- leak-free train checkpointing ----------------
        if frac > 0.5 and (time.time() - last_ckpt > min(60.0, budget_s * 0.2)):
            t0 = time.time()
            sc_raw = evaluate(model, scenes, n_episodes=300, seed=555)["score"]
            sc_ema = evaluate(ema_model, scenes, n_episodes=300, seed=555)["score"]
            if sc_raw > best_train_score:
                best_train_score = sc_raw
                best_model = copy.deepcopy(model).eval()
            if sc_ema > best_train_score:
                best_train_score = sc_ema
                best_model = copy.deepcopy(ema_model).eval()
            model.train()
            t_eval += time.time() - t0
            last_ckpt = time.time()

        # ---------------- monitoring ----------------
        if time.time() - last_eval > cfg.eval_every_minutes * 60:
            t0 = time.time()
            stats = runner.pop_stats() or {}
            r = evaluate(model, local_scenes, n_episodes=200, seed=999)
            model.train()
            t_eval += time.time() - t0
            last_eval = time.time()
            print(
                f"{(time.time() - t_start - t_eval) / 60:5.1f} min  iteration {it}  env steps {runner.total_steps}  "
                f"training score {stats.get('score', float('nan')):6.3f}  evaluation score {r['score']:6.3f}  "
                f"success {r['success_rate']:.3f}  min_std {cur_min_std:.3f}",
                flush=True,
            )

    cands = [model, ema_model, best_model]
    scores = [evaluate(m, scenes, n_episodes=500, seed=777)["score"] for m in cands]
    return cands[int(np.argmax(scores))]


if __name__ == "__main__":
    policy = fine_tune(load_policy("base_policy.safetensors"), load_scenes("scenes_train.npz"),
                       load_scenes("scenes_local.npz"))
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
