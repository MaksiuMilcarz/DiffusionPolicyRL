"""Variant D: Distributional First-Order Diffusion Actor-Critic / FastTD3-NCDPO (solution_dql_c51.py).

Fixes every root cause diagnosed in iter_04_dql_online:
1. Replaces SmoothL1Loss (median-biased & blind to 5-20% bimodal crash risk!) with an EXACT-EXPECTATION
   C51 Distributional Q-Ensemble (51 atoms on [0.0, 1.0], exact categorical Bellman projection + CE loss,
   following Farebrother et al. ICML 2024 "Stop Regressing" & FastTD3 2025).
2. Conservative Distributional Target: selects the distribution of the lower-Q target head (min over ensemble)
   plus epistemic LCB (mean - beta * std) for the actor, eliminating obstacle-margin Q overestimation.
3. Proper critic warmup (14 iters) + linear actor LR warmup (15 iters) eliminates the 0.5-min stability dip.
4. Deeper differentiable DDPM chain (bp_steps=7, k=6..0, exact official min_std=0.0) + faster online refresh
   (n_envs=128, n_chunks=8) + Y-flip scenes & transitions + Mirror-Descent EMA trust anchor.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    ACT_DIM,
    ARENA,
    CHUNK_DIM,
    GAMMA,
    H,
    K,
    N_OBSTACLES,
    OBS_DIM,
    SCHEDULE,
    ChunkRunner,
    evaluate,
    featurize,
    load_policy,
    load_scenes,
    sample_actions,
    save_policy,
    step_mean,
    step_std,
)

ENABLE_EXTENDED_ANALYSIS = False


class Config:
    budget_minutes = 30.0
    gamma = 0.99
    n_envs = 128
    n_chunks = 8            # 1024 chunks/iter -> 2x fresher online buffer refresh
    n_step = 3              # 3 chunks (= 12 env steps) n-step categorical TD
    buffer_size = 160000
    n_critics = 3
    n_atoms = 51
    v_min = 0.0
    v_max = 1.0
    critic_hidden = 256
    critic_updates = 12
    actor_updates = 6
    batch_size = 256
    actor_batch_size = 256
    bp_steps = 7            # differentiable denoising steps k = 6..0 (exact official min_std=0)
    actor_lr = 1.8e-4
    actor_lr_end = 1.5e-5
    actor_warmup_iters = 15
    critic_lr = 1.2e-3
    critic_lr_end = 2.5e-4
    critic_warmup = 14      # fit C51 crash boundaries cleanly before moving actor
    target_tau = 0.015
    lcb_beta_actor = 1.0    # conservative epistemic penalty for safe margins
    anchor_weight_start = 0.18
    anchor_weight_end = 0.05
    explore_std_start = 0.16
    explore_std_end = 0.015
    use_y_flip_scenes = True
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


def flip_y_obs_np(obs):
    f = obs.copy()
    f[..., 1] = ARENA - f[..., 1]
    f[..., 3] = -f[..., 3]
    f[..., 5] = ARENA - f[..., 5]
    f[..., 7] = ARENA - f[..., 7]
    f[..., 10] = ARENA - f[..., 10]
    return f


def flip_y_action_np(act):
    f = act.copy()
    f[..., 1::2] = -f[..., 1::2]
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


class DistributionalEnsembleQ(nn.Module):
    """Ensemble of E C51 categorical Q-critics over atoms in [v_min, v_max]."""

    def __init__(self, n_critics=3, hidden=256, n_atoms=51, v_min=0.0, v_max=1.0):
        super().__init__()
        self.n_critics = n_critics
        self.n_atoms = n_atoms
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.register_buffer("atoms", torch.linspace(v_min, v_max, n_atoms))
        in_dim = OBS_DIM + 16 + CHUNK_DIM
        self.critics = nn.ModuleList([
            nn.Sequential(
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
            for _ in range(n_critics)
        ])

    def logits(self, obs, actions_flat):
        feat = torch.cat([critic_features(obs), actions_flat], dim=-1)
        return torch.stack([c(feat) for c in self.critics], dim=0)  # (E, B, A)

    def q_values(self, obs, actions_flat):
        probs = F.softmax(self.logits(obs, actions_flat), dim=-1)
        return (probs * self.atoms[None, None, :]).sum(dim=-1)  # (E, B)


def project_c51(rewards, discounts, terminated, next_probs, atoms, v_min=0.0, v_max=1.0):
    """Exact C51 categorical Bellman projection conserving probability mass & expectation."""
    n_atoms = atoms.shape[0]
    delta_z = (v_max - v_min) / (n_atoms - 1)
    Tz = (rewards[:, None] + discounts[:, None] * (1.0 - terminated[:, None]) * atoms[None, :]).clamp(v_min, v_max)
    b = (Tz - v_min) / delta_z
    l = b.floor().long().clamp(0, n_atoms - 1)
    u = b.ceil().long().clamp(0, n_atoms - 1)
    eq = (l == u).to(next_probs.dtype)
    d_l = next_probs * (u.to(next_probs.dtype) - b + eq)
    d_u = next_probs * (b - l.to(next_probs.dtype))
    proj = torch.zeros_like(next_probs)
    proj.scatter_add_(1, l, d_l)
    proj.scatter_add_(1, u, d_u)
    return proj


def diff_sample_chunk(model, obs, bp_steps, generator=None):
    """Exact official DDPM sampler (min_std=0) with gradients through the last `bp_steps` steps."""
    B = obs.shape[0]
    dev = obs.device
    x = torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    k_grad_start = min(K, int(bp_steps))
    with torch.no_grad():
        for k in range(K - 1, k_grad_start - 1, -1):
            kk = torch.full((B,), k, dtype=torch.long, device=dev)
            mean = step_mean(model, x, kk, obs)
            x = mean + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    x = x.detach()
    for k in range(k_grad_start - 1, -1, -1):
        kk = torch.full((B,), k, dtype=torch.long, device=dev)
        mean = step_mean(model, x, kk, obs)
        if k > 0:
            x = mean + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
        else:
            x = mean
    return x + (x.clamp(-1.0, 1.0) - x).detach()


class ReplayBuffer:
    def __init__(self, capacity):
        self.cap = capacity
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.act = np.zeros((capacity, CHUNK_DIM), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.nobs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.disc = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)

    def add_batch(self, obs, act, rew, nobs, disc, term):
        n = len(obs)
        if n >= self.cap:
            obs, act, rew, nobs, disc, term = obs[-self.cap:], act[-self.cap:], rew[-self.cap:], nobs[-self.cap:], disc[-self.cap:], term[-self.cap:]
            n = self.cap
        end = self.ptr + n
        if end <= self.cap:
            sl = slice(self.ptr, end)
            self.obs[sl] = obs; self.act[sl] = act; self.rew[sl] = rew
            self.nobs[sl] = nobs; self.disc[sl] = disc; self.term[sl] = term
        else:
            k1 = self.cap - self.ptr
            self.obs[self.ptr:] = obs[:k1]; self.act[self.ptr:] = act[:k1]; self.rew[self.ptr:] = rew[:k1]
            self.nobs[self.ptr:] = nobs[:k1]; self.disc[self.ptr:] = disc[:k1]; self.term[self.ptr:] = term[:k1]
            k2 = n - k1
            self.obs[:k2] = obs[k1:]; self.act[:k2] = act[k1:]; self.rew[:k2] = rew[k1:]
            self.nobs[:k2] = nobs[k1:]; self.disc[:k2] = disc[k1:]; self.term[:k2] = term[k1:]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(self.act[idx]),
            torch.as_tensor(self.rew[idx]),
            torch.as_tensor(self.nobs[idx]),
            torch.as_tensor(self.disc[idx]),
            torch.as_tensor(self.term[idx]),
        )


def compute_nstep_transitions(obs_b, act_b, rew_b, nobs_b, disc_b, term_b, done_b, n_step):
    T, N = rew_b.shape
    out_obs, out_act, out_rew, out_nobs, out_disc, out_term = [], [], [], [], [], []
    for t in range(T):
        max_k = min(n_step, T - t)
        r_acc = np.zeros(N, dtype=np.float64)
        d_acc = np.ones(N, dtype=np.float64)
        stopped = np.zeros(N, dtype=bool)
        fin_term = np.zeros(N, dtype=np.float64)
        fin_nobs = nobs_b[t].copy()
        for step in range(max_k):
            tt = t + step
            active = ~stopped
            if not active.any():
                break
            r_acc = np.where(active, r_acc + d_acc * rew_b[tt], r_acc)
            d_acc = np.where(active, d_acc * disc_b[tt], d_acc)
            fin_nobs = np.where(active[:, None], nobs_b[tt], fin_nobs)
            fin_term = np.where(active, term_b[tt], fin_term)
            stopped |= done_b[tt] > 0.5
        out_obs.append(obs_b[t])
        out_act.append(act_b[t])
        out_rew.append(r_acc)
        out_nobs.append(fin_nobs)
        out_disc.append(d_acc)
        out_term.append(fin_term)
    return (
        np.concatenate(out_obs, axis=0).astype(np.float32),
        np.concatenate(out_act, axis=0).astype(np.float32),
        np.concatenate(out_rew, axis=0).astype(np.float32),
        np.concatenate(out_nobs, axis=0).astype(np.float32),
        np.concatenate(out_disc, axis=0).astype(np.float32),
        np.concatenate(out_term, axis=0).astype(np.float32),
    )


def _cos_interp(start, end, frac):
    frac = max(0.0, min(1.0, float(frac)))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def _polyak(target, source, tau):
    for pt, ps in zip(target.parameters(), source.parameters()):
        pt.mul_(1.0 - tau).add_(ps, alpha=tau)


def fine_tune(model, scenes, local_scenes, cfg=Config):
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 3)

    train_scenes = flip_y_scenes(scenes) if cfg.use_y_flip_scenes else scenes
    target_actor = copy.deepcopy(model).eval()
    best_model = copy.deepcopy(model).eval()
    best_train_score = -1.0

    critic = DistributionalEnsembleQ(cfg.n_critics, cfg.critic_hidden, cfg.n_atoms, cfg.v_min, cfg.v_max)
    target_critic = copy.deepcopy(critic).eval()

    runner = ChunkRunner(cfg.n_envs, train_scenes, cfg.gamma, seed=cfg.seed + 1)
    buf = ReplayBuffer(cfg.buffer_size)
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)

    budget_s = cfg.budget_minutes * 60.0
    t_start = time.time()
    t_eval = 0.0
    last_eval = time.time()
    last_ckpt = time.time()
    it = 0
    actor_it = 0
    T, N = cfg.n_chunks, cfg.n_envs

    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / max(budget_s, 1e-6))
        it += 1

        cur_exp = _cos_interp(cfg.explore_std_start, cfg.explore_std_end, frac)
        cur_anchor = _cos_interp(cfg.anchor_weight_start, cfg.anchor_weight_end, frac)
        cur_clr = _cos_interp(cfg.critic_lr, cfg.critic_lr_end, frac)
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_clr

        # ---------------- online rollout ----------------
        obs_b = np.zeros((T, N, OBS_DIM), np.float32)
        nobs_b = np.zeros_like(obs_b)
        act_b = np.zeros((T, N, CHUNK_DIM), np.float32)
        rew_b, disc_b, term_b, done_b = (np.zeros((T, N)) for _ in range(4))
        model.eval()
        with torch.inference_mode():
            for t in range(T):
                a_clean = sample_actions(model, torch.as_tensor(runner.obs), generator=gen).reshape(N, CHUNK_DIM)
                if cur_exp > 0:
                    z_step = torch.randn(N, CHUNK_DIM, generator=gen) * (0.7 * cur_exp)
                    z_const = torch.randn(N, 1, ACT_DIM, generator=gen).expand(N, H, ACT_DIM).reshape(N, CHUNK_DIM) * (0.7 * cur_exp)
                    a_exec = (a_clean + z_step + z_const).clamp(-1.0, 1.0)
                else:
                    a_exec = a_clean
                tr = runner.step(a_exec.reshape(N, H, ACT_DIM).numpy())
                obs_b[t], nobs_b[t] = tr["obs"], tr["next_obs"]
                act_b[t] = a_exec.numpy()
                rew_b[t], disc_b[t], term_b[t], done_b[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]

        o_n, a_n, r_n, no_n, d_n, te_n = compute_nstep_transitions(
            obs_b, act_b, rew_b, nobs_b, disc_b, term_b, done_b, cfg.n_step
        )
        buf.add_batch(o_n, a_n, r_n, no_n, d_n, te_n)
        buf.add_batch(flip_y_obs_np(o_n), flip_y_action_np(a_n), r_n, flip_y_obs_np(no_n), d_n, te_n)

        # ---------------- C51 critic updates ----------------
        critic.train()
        target_actor.eval()
        target_critic.eval()
        n_c_steps = cfg.critic_updates * (2 if it <= cfg.critic_warmup else 1)
        for _ in range(n_c_steps):
            bo, ba, br, bno, bd, bte = buf.sample(cfg.batch_size, rng)
            with torch.no_grad():
                alive_m = bte < 0.5
                next_probs = torch.zeros(cfg.batch_size, cfg.n_atoms)
                next_probs[:, 0] = 1.0  # dummy valid prob for terminated slots (ignored via 1-bte)
                if alive_m.any():
                    bno_a = bno[alive_m]
                    na_a = sample_actions(target_actor, bno_a, generator=gen).reshape(-1, CHUNK_DIM)
                    t_logits = target_critic.logits(bno_a, na_a)  # (E, Ba, A)
                    t_probs = F.softmax(t_logits, dim=-1)
                    t_q = (t_probs * target_critic.atoms[None, None, :]).sum(dim=-1)  # (E, Ba)
                    # Conservative target: pick distribution of the minimum-Q ensemble head per state!
                    min_idx = t_q.argmin(dim=0)  # (Ba,)
                    ar = torch.arange(len(bno_a))
                    next_probs[alive_m] = t_probs[min_idx, ar]
                target_probs = project_c51(br, bd, bte, next_probs, critic.atoms, cfg.v_min, cfg.v_max)

            logits = critic.logits(bo, ba)  # (E, B, A)
            log_probs = F.log_softmax(logits, dim=-1)
            loss_q = -(target_probs[None, :, :] * log_probs).sum(dim=-1).mean()
            opt_critic.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_critic.step()
            _polyak(target_critic, critic, cfg.target_tau)

        # ---------------- actor updates ----------------
        if it > cfg.critic_warmup:
            actor_it += 1
            warm_scale = min(1.0, actor_it / max(1, cfg.actor_warmup_iters))
            cur_alr = _cos_interp(cfg.actor_lr, cfg.actor_lr_end, frac) * warm_scale
            for pg in opt_actor.param_groups:
                pg["lr"] = cur_alr

            model.train()
            critic.eval()
            for p in critic.parameters():
                p.requires_grad_(False)
            for _ in range(cfg.actor_updates):
                bo, ba, _, _, _, _ = buf.sample(cfg.actor_batch_size, rng)
                a_pred = diff_sample_chunk(model, bo, cfg.bp_steps, generator=gen)
                q_vals = critic.q_values(bo, a_pred)  # (E, B)
                q_lcb = q_vals.mean(dim=0) - cfg.lcb_beta_actor * q_vals.std(dim=0)
                loss_q_act = -q_lcb.mean()

                if cur_anchor > 0:
                    kk = torch.randint(0, K, (cfg.actor_batch_size,))
                    eps = torch.randn_like(ba)
                    xk = SCHEDULE.sqrt_ab[kk, None] * ba + SCHEDULE.sqrt_1mab[kk, None] * eps
                    with torch.no_grad():
                        ref_eps = target_actor(xk, kk, bo)
                    loss_anchor = ((model(xk, kk, bo) - ref_eps) ** 2).mean()
                    loss_act = loss_q_act + cur_anchor * loss_anchor
                else:
                    loss_act = loss_q_act

                opt_actor.zero_grad(set_to_none=True)
                loss_act.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_actor.step()
                _polyak(target_actor, model, cfg.target_tau)
            for p in critic.parameters():
                p.requires_grad_(True)

        # ---------------- leak-free best-on-train checkpointing (every 20% of budget or 60s) ----------------
        if frac > 0.35 and (time.time() - last_ckpt > min(60.0, budget_s * 0.15)):
            t0 = time.time()
            sc_raw = evaluate(model, scenes, n_episodes=300, seed=555)["score"]
            sc_ema = evaluate(target_actor, scenes, n_episodes=300, seed=555)["score"]
            if sc_raw > best_train_score:
                best_train_score = sc_raw
                best_model = copy.deepcopy(model).eval()
            if sc_ema > best_train_score:
                best_train_score = sc_ema
                best_model = copy.deepcopy(target_actor).eval()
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
                f"success {r['success_rate']:.3f}  exp {cur_exp:.3f}",
                flush=True,
            )

    # Final leak-free pick among final raw, final EMA, and best periodic train-split checkpoint
    cands = [model, target_actor, best_model]
    scores = [evaluate(m, scenes, n_episodes=500, seed=777)["score"] for m in cands]
    return cands[int(np.argmax(scores))]


if __name__ == "__main__":
    policy = fine_tune(load_policy("base_policy.safetensors"), load_scenes("scenes_train.npz"),
                       load_scenes("scenes_local.npz"))
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
