"""Variant B: Paired-Scene Full-Episode Dr.GRPO + GAE Hybrid DPPO (solution_grpo_dppo.py).

2026 LLM-to-Robotics Paradigm:
- Rolls out G=8 parallel copies on each of M=32 identical scenes (256 total envs) to FULL episode completion
  using active-only denoiser batching (finished envs skip NN inference!).
- Zero truncation bias: every chunk has exact terminal Monte-Carlo discounted return G_t.
- Zero-critic-bias route comparison (Dr.GRPO): within each scene group m, computes R_{m,g} - mean_{g'} R_{m,g'}
  (without dividing by per-group std, preserving reward-gap magnitude across scenes!).
- Hybrid advantage: blends chunk-level GAE (sharp obstacle/crash localization) with early-weighted within-scene
  Dr.GRPO advantage (decisive optimal route selection), plus Y-flip augmented scenes & geometric critic.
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
    H,
    K,
    N_OBSTACLES,
    OBS_DIM,
    OBST_NOISE,
    FrozenEarly,
    NavEnv,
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
    n_scenes_per_iter = 32   # M distinct scenes per rollout
    group_size = 8           # G parallel rollouts per scene -> 256 episodes/iter
    epochs = 4
    minibatch = 2048
    actor_lr = 2.5e-4
    actor_lr_end = 2.5e-5
    critic_lr = 1.5e-3
    critic_lr_end = 3e-4
    critic_warmup = 3
    clip_start = 0.15
    clip_end = 0.05
    target_kl = 0.04
    min_std_start = 0.16
    min_std_end = 0.03
    ft_steps = 6
    freeze_early = False
    denoise_gamma = 0.95
    grpo_weight_start = 0.45  # weight on within-scene Dr.GRPO advantage vs chunk GAE
    grpo_weight_end = 0.25
    grpo_time_decay = 0.95    # slightly emphasizes early route-choosing chunks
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
    def __init__(self, hidden=256):
        super().__init__()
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
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(critic_features(obs)).squeeze(-1)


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


class GroupedEpisodeCollector:
    """Collects M scenes x G parallel full episodes with active-only denoiser inference."""

    def __init__(self, scenes, n_scenes_per_iter, group_size, gamma, seed=0):
        self.scenes = scenes
        self.n_total_scenes = len(scenes["start"])
        self.M = n_scenes_per_iter
        self.G = group_size
        self.N = self.M * self.G
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.env = NavEnv(self.N, scenes, seed=seed + 100)
        self.total_steps = 0
        self.recent_scores = []

    def collect(self, model, critic, min_std, gen):
        M, G, N = self.M, self.G, self.N
        scene_ids = self.rng.integers(0, self.n_total_scenes, size=M)
        rep_ids = np.repeat(scene_ids, G)

        env = self.env
        env.p = self.scenes["start"][rep_ids].copy()
        env.goal = self.scenes["goal"][rep_ids].copy()
        env.centers = self.scenes["centers"][rep_ids].copy()
        env.radii = self.scenes["radii"][rep_ids].copy()
        # Independent true obstacle radii per episode (exact environment physics!)
        env.radii_true = env.radii + OBST_NOISE * np.abs(env.rng.standard_normal(env.radii.shape))
        env.v[:] = 0.0
        env.t[:] = 0

        obs = env.obs()
        alive = np.ones(N, dtype=bool)
        succ_ep = np.zeros(N, dtype=bool)

        obs_list, nobs_list = [], []
        chain_list, logp_list = [], []
        rew_list, disc_list, term_list, done_list, mask_list = [], [], [], [], []
        gamma_pow = self.gamma ** np.arange(H)[None, :]

        model.eval()
        critic.eval()
        with torch.inference_mode():
            while alive.any():
                act_idx = np.flatnonzero(alive)
                obs_act = torch.as_tensor(obs[act_idx])
                ch_act, lp_act = sample_with_chain(model, obs_act, min_std, gen)
                a_act = ch_act[:, -1].clamp(-1.0, 1.0).reshape(len(act_idx), H, 2).numpy()

                actions_full = np.zeros((N, H, 2), dtype=np.float32)
                actions_full[act_idx] = a_act
                obs0 = obs.copy()
                nobs, rew_h, term, trunc, n_exec, succ, _ = env.step_chunk(actions_full, alive)

                self.total_steps += int(n_exec.sum())
                done = term | trunc
                succ_ep |= succ

                # Pack dense step tensors (only active entries will be gathered)
                ch_full = torch.zeros(N, K + 1, CHUNK_DIM)
                lp_full = torch.zeros(N, K)
                ch_full[act_idx] = ch_act
                lp_full[act_idx] = lp_act

                obs_list.append(obs0)
                nobs_list.append(nobs.copy())
                chain_list.append(ch_full)
                logp_list.append(lp_full)
                rew_list.append((rew_h * gamma_pow).sum(1))
                disc_list.append(self.gamma ** n_exec)
                term_list.append(term.astype(np.float64))
                done_list.append(done.astype(np.float64))
                mask_list.append(alive.copy())

                alive &= ~done
                obs = nobs

            T = len(obs_list)
            obs_arr = np.stack(obs_list)    # (T, N, OBS_DIM)
            nobs_arr = np.stack(nobs_list)  # (T, N, OBS_DIM)
            mask_arr = np.stack(mask_list)  # (T, N)

            # Evaluate critic ONLY on valid (active) transitions for speed
            valid_flat = mask_arr.reshape(-1)
            v_flat = np.zeros(T * N, dtype=np.float64)
            nv_flat = np.zeros(T * N, dtype=np.float64)
            v_flat[valid_flat] = critic(torch.as_tensor(obs_arr.reshape(T * N, -1)[valid_flat])).numpy()
            nv_flat[valid_flat] = critic(torch.as_tensor(nobs_arr.reshape(T * N, -1)[valid_flat])).numpy()
            v_arr = v_flat.reshape(T, N)
            nv_arr = nv_flat.reshape(T, N)

        rew_arr = np.stack(rew_list)
        disc_arr = np.stack(disc_list)
        term_arr = np.stack(term_list)
        done_arr = np.stack(done_list)
        chain_arr = torch.stack(chain_list)  # (T, N, K+1, CHUNK_DIM)
        logp_arr = torch.stack(logp_list)    # (T, N, K)

        # Zero out inactive slots before GAE
        rew_arr *= mask_arr
        v_arr *= mask_arr
        nv_arr *= mask_arr
        # Standard GAE on exact complete episodes
        adv_gae, ret_gae = compute_gae(rew_arr, v_arr, nv_arr, disc_arr, term_arr, done_arr, lam=0.95)

        # Episode-level exact official returns for Dr.GRPO within-scene baseline
        ep_returns = np.where(succ_ep, GAMMA ** (env.t - 1.0), 0.0)
        self.recent_scores.extend(ep_returns.tolist())
        ep_ret_mg = ep_returns.reshape(M, G)
        # Dr.GRPO: subtract within-scene group mean (no per-group std division!)
        grp_adv_mg = ep_ret_mg - ep_ret_mg.mean(axis=1, keepdims=True)
        grp_adv_n = grp_adv_mg.reshape(N)  # (N,)

        # Broadcast to (T, N) with gentle time decay favoring early route-deciding chunks
        t_idx = np.arange(T, dtype=np.float64)[:, None]
        return {
            "obs": obs_arr,
            "chain": chain_arr,
            "logp": logp_arr,
            "mask": mask_arr,
            "adv_gae": adv_gae,
            "ret": ret_gae,
            "grp_adv": np.broadcast_to(grp_adv_n[None, :], (T, N)).copy(),
            "t_idx": np.broadcast_to(t_idx, (T, N)).copy(),
        }

    def pop_mean_score(self):
        if not self.recent_scores:
            return float("nan")
        s = float(np.mean(self.recent_scores))
        self.recent_scores = []
        return s


def fine_tune(model, scenes, local_scenes, cfg=Config):
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_scenes = flip_y_scenes(scenes) if cfg.use_y_flip_scenes else scenes
    if cfg.freeze_early and cfg.ft_steps < K:
        model = FrozenEarly(copy.deepcopy(model), model, cfg.ft_steps)
    ema_model = copy.deepcopy(model).eval()

    collector = GroupedEpisodeCollector(
        train_scenes, cfg.n_scenes_per_iter, cfg.group_size, cfg.gamma, seed=cfg.seed + 1
    )
    critic = ValueFunction()
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)
    chain_steps = np.arange(K - cfg.ft_steps, K)
    w_table = torch.tensor([cfg.denoise_gamma ** (K - 1 - jj) for jj in range(K)], dtype=torch.float32)

    budget_s = cfg.budget_minutes * 60.0
    t_start = time.time()
    t_eval = 0.0
    last_eval = time.time()
    it = 0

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
        cur_grpo_w = _cos_interp(cfg.grpo_weight_start, cfg.grpo_weight_end, frac)
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_critic_lr

        batch = collector.collect(model, critic, cur_min_std, gen)
        mask = batch["mask"]
        obs_t = torch.as_tensor(batch["obs"][mask], dtype=torch.float32)
        chain_t = batch["chain"][torch.as_tensor(mask)]
        logp_t = batch["logp"][torch.as_tensor(mask)]
        ret_t = torch.as_tensor(batch["ret"][mask], dtype=torch.float32)

        adv_gae = batch["adv_gae"][mask]
        adv_gae_n = (adv_gae - adv_gae.mean()) / (adv_gae.std() + 1e-8)

        adv_grp = batch["grp_adv"][mask]
        adv_grp_n = (adv_grp - adv_grp.mean()) / (adv_grp.std() + 1e-8)

        t_w = cur_grpo_w * (cfg.grpo_time_decay ** batch["t_idx"][mask])
        adv_blend = (1.0 - t_w) * adv_gae_n + t_w * adv_grp_n
        adv_t = torch.as_tensor((adv_blend - adv_blend.mean()) / (adv_blend.std() + 1e-8), dtype=torch.float32)

        B = obs_t.shape[0]
        model.train()
        critic.train()

        # ---------------- critic ----------------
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
                loss_c = F.smooth_l1_loss(critic(obs_c[idx]), ret_c[idx], beta=0.1)
                opt_critic.zero_grad(set_to_none=True)
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                opt_critic.step()

        # ---------------- actor ----------------
        if it > cfg.critic_warmup:
            pairs_b = np.repeat(np.arange(B), len(chain_steps))
            pairs_j = np.tile(chain_steps, B)
            n_pairs = len(pairs_b)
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

        # ---------------- monitoring ----------------
        if time.time() - last_eval > cfg.eval_every_minutes * 60:
            t0 = time.time()
            tr_sc = collector.pop_mean_score()
            r = evaluate(model, local_scenes, n_episodes=200, seed=999)
            model.train()
            t_eval += time.time() - t0
            last_eval = time.time()
            print(
                f"{(time.time() - t_start - t_eval) / 60:5.1f} min  iteration {it}  env steps {collector.total_steps}  "
                f"training score {tr_sc:6.3f}  evaluation score {r['score']:6.3f}  "
                f"success {r['success_rate']:.3f}  min_std {cur_min_std:.3f}",
                flush=True,
            )

    r_raw = evaluate(model, scenes, n_episodes=400, seed=777)["score"]
    r_ema = evaluate(ema_model, scenes, n_episodes=400, seed=777)["score"]
    return ema_model if r_ema > r_raw else model


if __name__ == "__main__":
    policy = fine_tune(load_policy("base_policy.safetensors"), load_scenes("scenes_train.npz"),
                       load_scenes("scenes_local.npz"))
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
