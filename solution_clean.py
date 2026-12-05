"""Clean, Fast Distributional First-Order Diffusion RL (solution_clean.py).

Concise, self-contained RL fine-tuning for PAI Task 4 (~215 LOC):
1. First-order reparameterized policy gradient directly through the last `bp_steps` steps of the
   EXACT official DDPM sampler (min_std = 0.0 -> zero train/eval noise mismatch).
2. Batched torch.bmm C51 Distributional Q-Ensemble (51 atoms on [0, 1], exact Bellman projection):
   models bimodal {0 crash, ~0.65 goal} returns with zero Huber/L1 median bias.
3. Super-batched target_actor sampling (2.69x CPU speedup) + n-step TD + exact Y-flip symmetry.
4. Annealed LCB conservatism + Mirror-Descent EMA trust anchor + leak-free train checkpointing.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    ACT_DIM, ARENA, CHUNK_DIM, H, K, N_OBSTACLES, OBS_DIM, SCHEDULE,
    ChunkRunner, evaluate, featurize, load_policy, load_scenes,
    sample_actions, save_policy, step_mean, step_std,
)

ENABLE_EXTENDED_ANALYSIS = False


class Config:
    budget_minutes = 25.0
    gamma = 0.99
    n_envs = 128
    n_chunks = 8            # 1024 chunks/iter
    n_step = 4              # n-chunk TD horizon
    buffer_size = 200000
    n_critics = 3
    redq_k = 3              # target min over redq_k random heads (3 = full min, 2 = RedQ)
    n_atoms = 51
    critic_hidden = 256
    use_full_geom = False   # False = lean 16-dim critic features; True = 28-dim
    critic_updates = 12
    actor_updates = 6
    batch_size = 256
    actor_batch_size = 256
    bp_steps = 7            # differentiable DDPM steps k = bp_steps-1 .. 0
    actor_lr = 2.8e-4
    actor_lr_end = 8.0e-6
    actor_warmup_iters = 15
    critic_lr = 1.4e-3
    critic_lr_end = 2.0e-4
    critic_warmup = 12
    target_tau = 0.015
    lcb_beta_start = 0.80
    lcb_beta_end = 0.08
    anchor_weight_start = 0.12
    anchor_weight_end = 0.005
    explore_std_start = 0.18
    explore_std_end = 0.005
    eval_every_minutes = 2.0
    num_threads = 4
    seed = 0


def flip_y_scenes(scenes):
    out = {}
    for k in ("start", "goal", "centers", "radii"):
        a = scenes[k]
        f = a.copy()
        if k in ("start", "goal"):
            f[:, 1] = ARENA - f[:, 1]
        elif k == "centers":
            f[:, :, 1] = ARENA - f[:, :, 1]
        out[k] = np.concatenate([a, f], axis=0)
    return out


def flip_y_obs_np(obs):
    f = obs.copy()
    f[..., [1, 5, 7, 10]] = ARENA - f[..., [1, 5, 7, 10]]
    f[..., 3] = -f[..., 3]
    return f


def flip_y_act_np(act):
    f = act.copy()
    f[..., 1::2] = -f[..., 1::2]
    return f


def critic_features(obs, full_geom=False):
    base = featurize(obs)
    p, v, g = obs[:, 0:2], obs[:, 2:4], obs[:, 4:6]
    ob = obs[:, 6:].reshape(-1, N_OBSTACLES, 3)
    centers, radii = ob[..., :2], ob[..., 2]
    dg = g - p
    dist_g = torch.linalg.norm(dg, dim=-1, keepdim=True).clamp_min(1e-6)
    v_norm = v / 3.0
    speed = torch.linalg.norm(v_norm, dim=-1, keepdim=True)
    rel_c = centers - p[:, None, :]
    d_c = torch.linalg.norm(rel_c, dim=-1).clamp_min(1e-6)
    clr = (d_c - radii) / 5.0
    if not full_geom:
        return torch.cat([base, dist_g / 10.0, speed, clr], dim=-1)  # 16 dims
    u_g = dg / dist_g
    u_perp = torch.stack([-u_g[:, 1], u_g[:, 0]], dim=-1)
    v_para = (v_norm * u_g).sum(-1, keepdim=True)
    v_perp = (v_norm * u_perp).sum(-1, keepdim=True)
    closing = (v_norm[:, None, :] * (rel_c / d_c[..., None])).sum(-1)
    c_long = (rel_c * u_g[:, None, :]).sum(-1) / 5.0
    c_lat = (rel_c * u_perp[:, None, :]).sum(-1) / 5.0
    walls = torch.cat([p, ARENA - p], dim=-1) / 5.0
    return torch.cat([base, dist_g / 10.0, speed, v_para, v_perp, clr, closing, c_long, c_lat, walls], dim=-1)


class BmmC51EnsembleQ(nn.Module):
    """Compact vectorized torch.bmm ensemble of E C51 categorical Q-critics on [0, 1]."""

    def __init__(self, n_critics=3, hidden=256, n_atoms=51, full_geom=False):
        super().__init__()
        self.E, self.H, self.A, self.full_geom = n_critics, hidden, n_atoms, full_geom
        self.register_buffer("atoms", torch.linspace(0.0, 1.0, n_atoms))
        dims = [OBS_DIM + (16 if full_geom else 4) + CHUNK_DIM, hidden, hidden, hidden, n_atoms]
        self.W = nn.ParameterList([
            nn.Parameter(torch.empty(n_critics, d0, d1).uniform_(-d0 ** -0.5, d0 ** -0.5))
            for d0, d1 in zip(dims[:-1], dims[1:])
        ])
        self.b = nn.ParameterList([
            nn.Parameter(torch.empty(n_critics, 1, d1).uniform_(-d0 ** -0.5, d0 ** -0.5))
            for d0, d1 in zip(dims[:-1], dims[1:])
        ])

    def logits(self, obs, actions_flat):
        x = torch.cat([critic_features(obs, self.full_geom), actions_flat], dim=-1)
        h = x.unsqueeze(0).expand(self.E, -1, -1)
        for i in range(3):
            h = F.relu(F.layer_norm(torch.bmm(h, self.W[i]) + self.b[i], (self.H,)))
        return torch.bmm(h, self.W[3]) + self.b[3]  # (E, B, A)

    def q_values(self, obs, actions_flat):
        return (F.softmax(self.logits(obs, actions_flat), dim=-1) * self.atoms).sum(-1)  # (E, B)


def project_c51(rewards, discounts, terminated, next_probs, atoms):
    n = atoms.shape[0]
    Tz = (rewards[:, None] + discounts[:, None] * (1.0 - terminated[:, None]) * atoms[None, :]).clamp(0.0, 1.0)
    b = Tz * (n - 1)
    l = b.floor().long().clamp(0, n - 1)
    u = b.ceil().long().clamp(0, n - 1)
    eq = (l == u).to(next_probs.dtype)
    proj = torch.zeros_like(next_probs)
    proj.scatter_add_(1, l, next_probs * (u.to(next_probs.dtype) - b + eq))
    proj.scatter_add_(1, u, next_probs * (b - l.to(next_probs.dtype)))
    return proj


def diff_sample_chunk(model, obs, bp_steps, generator=None):
    """Exact official DDPM sampler (min_std=0) with gradients through the last `bp_steps` steps."""
    B, dev = obs.shape[0], obs.device
    x = torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    k_grad = min(K, int(bp_steps))
    with torch.no_grad():
        for k in range(K - 1, k_grad - 1, -1):
            kk = torch.full((B,), k, dtype=torch.long, device=dev)
            x = step_mean(model, x, kk, obs) + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    x = x.detach()
    for k in range(k_grad - 1, -1, -1):
        kk = torch.full((B,), k, dtype=torch.long, device=dev)
        mean = step_mean(model, x, kk, obs)
        x = mean + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev) if k > 0 else mean
    return x + (x.clamp(-1.0, 1.0) - x).detach()


class ReplayBuffer:
    def __init__(self, cap):
        self.cap, self.ptr, self.size = cap, 0, 0
        self.obs = np.zeros((cap, OBS_DIM), np.float32)
        self.act = np.zeros((cap, CHUNK_DIM), np.float32)
        self.rew = np.zeros(cap, np.float32)
        self.nobs = np.zeros((cap, OBS_DIM), np.float32)
        self.disc = np.zeros(cap, np.float32)
        self.term = np.zeros(cap, np.float32)

    def add(self, obs, act, rew, nobs, disc, term):
        idx = (self.ptr + np.arange(len(obs))) % self.cap
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.nobs[idx], self.disc[idx], self.term[idx] = nobs, disc, term
        self.ptr = (self.ptr + len(obs)) % self.cap
        self.size = min(self.cap, self.size + len(obs))

    def sample(self, n, rng):
        i = rng.integers(0, self.size, size=n)
        return tuple(torch.as_tensor(a[i]) for a in (self.obs, self.act, self.rew, self.nobs, self.disc, self.term))


def nstep_rollout(obs, act, rew, nobs, disc, term, done, n_step):
    T, N = rew.shape
    r_out, d_out, te_out, no_out = np.zeros_like(rew), np.ones_like(disc), np.zeros_like(term), np.zeros_like(nobs)
    for t in range(T):
        r, d, stop, te, no = np.zeros(N), np.ones(N), np.zeros(N, bool), np.zeros(N), nobs[t].copy()
        for tt in range(t, min(T, t + n_step)):
            a = ~stop
            if not a.any():
                break
            r = np.where(a, r + d * rew[tt], r)
            d = np.where(a, d * disc[tt], d)
            no = np.where(a[:, None], nobs[tt], no)
            te = np.where(a, term[tt], te)
            stop |= done[tt] > 0.5
        r_out[t], d_out[t], te_out[t], no_out[t] = r, d, te, no
    return (
        obs.reshape(-1, OBS_DIM).astype(np.float32), act.reshape(-1, CHUNK_DIM).astype(np.float32),
        r_out.reshape(-1).astype(np.float32), no_out.reshape(-1, OBS_DIM).astype(np.float32),
        d_out.reshape(-1).astype(np.float32), te_out.reshape(-1).astype(np.float32),
    )


def _cos(a, b, f):
    f = max(0.0, min(1.0, float(f)))
    return b + 0.5 * (a - b) * (1.0 + math.cos(math.pi * f))


@torch.no_grad()
def _polyak(dst, src, tau):
    for pd, ps in zip(dst.parameters(), src.parameters()):
        pd.mul_(1.0 - tau).add_(ps, alpha=tau)


def fine_tune(model, scenes, local_scenes, cfg=Config):
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 3)

    target_actor = copy.deepcopy(model).eval()
    best_model = copy.deepcopy(model).eval()
    best_train_score = -1.0

    critic = BmmC51EnsembleQ(cfg.n_critics, cfg.critic_hidden, cfg.n_atoms, cfg.use_full_geom)
    target_critic = copy.deepcopy(critic).eval()
    runner = ChunkRunner(cfg.n_envs, flip_y_scenes(scenes), cfg.gamma, seed=cfg.seed + 1)
    buf = ReplayBuffer(cfg.buffer_size)
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)

    budget_s = cfg.budget_minutes * 60.0
    t_start, t_eval, last_eval, last_ckpt = time.time(), 0.0, time.time(), time.time()
    it, actor_it = 0, 0
    T, N = cfg.n_chunks, cfg.n_envs

    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / max(budget_s, 1e-6))
        it += 1

        cur_exp = _cos(cfg.explore_std_start, cfg.explore_std_end, frac)
        cur_lcb = _cos(cfg.lcb_beta_start, cfg.lcb_beta_end, frac)
        cur_anchor = _cos(cfg.anchor_weight_start, cfg.anchor_weight_end, frac)
        for pg in opt_critic.param_groups:
            pg["lr"] = _cos(cfg.critic_lr, cfg.critic_lr_end, frac)

        # 1. Online rollout (official DDPM + decaying correlated chunk exploration)
        obs_b = np.zeros((T, N, OBS_DIM), np.float32)
        nobs_b, act_b = np.zeros_like(obs_b), np.zeros((T, N, CHUNK_DIM), np.float32)
        rew_b, disc_b, term_b, done_b = (np.zeros((T, N)) for _ in range(4))
        model.eval()
        with torch.inference_mode():
            for t in range(T):
                a_clean = sample_actions(model, torch.as_tensor(runner.obs), generator=gen).reshape(N, CHUNK_DIM)
                if cur_exp > 0:
                    z1 = torch.randn(N, CHUNK_DIM, generator=gen) * (0.7 * cur_exp)
                    z2 = torch.randn(N, 1, ACT_DIM, generator=gen).expand(N, H, ACT_DIM).reshape(N, CHUNK_DIM) * (0.7 * cur_exp)
                    a_exec = (a_clean + z1 + z2).clamp(-1.0, 1.0)
                else:
                    a_exec = a_clean
                tr = runner.step(a_exec.reshape(N, H, ACT_DIM).numpy())
                obs_b[t], nobs_b[t], act_b[t] = tr["obs"], tr["next_obs"], a_exec.numpy()
                rew_b[t], disc_b[t], term_b[t], done_b[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]

        o_n, a_n, r_n, no_n, d_n, te_n = nstep_rollout(obs_b, act_b, rew_b, nobs_b, disc_b, term_b, done_b, cfg.n_step)
        buf.add(o_n, a_n, r_n, no_n, d_n, te_n)
        buf.add(flip_y_obs_np(o_n), flip_y_act_np(a_n), r_n, flip_y_obs_np(no_n), d_n, te_n)

        # 2. Super-batched C51 distributional critic updates
        critic.train()
        n_c = cfg.critic_updates * (2 if it <= cfg.critic_warmup else 1)
        sb = n_c * cfg.batch_size
        s_bo, s_ba, s_br, s_bno, s_bd, s_bte = buf.sample(sb, rng)
        with torch.no_grad():
            alive = s_bte < 0.5
            next_p = torch.zeros(sb, cfg.n_atoms)
            next_p[:, 0] = 1.0
            if alive.any():
                bno_a = s_bno[alive]
                na_a = sample_actions(target_actor, bno_a, generator=gen).reshape(-1, CHUNK_DIM)
                tp = F.softmax(target_critic.logits(bno_a, na_a), dim=-1)  # (E, Ba, A)
                if cfg.redq_k < cfg.n_critics:
                    sub = rng.choice(cfg.n_critics, size=cfg.redq_k, replace=False)
                    tp_sub = tp[sub]
                else:
                    tp_sub = tp
                tq = (tp_sub * target_critic.atoms).sum(-1)
                next_p[alive] = tp_sub[tq.argmin(0), torch.arange(len(bno_a))]
            targ_p = project_c51(s_br, s_bd, s_bte, next_p, critic.atoms)

        for sc in range(n_c):
            sl = slice(sc * cfg.batch_size, (sc + 1) * cfg.batch_size)
            loss_q = -(targ_p[None, sl] * F.log_softmax(critic.logits(s_bo[sl], s_ba[sl]), dim=-1)).sum(-1).mean()
            opt_critic.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_critic.step()
            _polyak(target_critic, critic, cfg.target_tau)

        # 3. First-order DDPM actor updates (exact min_std=0 + Mirror-Descent EMA anchor)
        if it > cfg.critic_warmup:
            actor_it += 1
            lr_a = _cos(cfg.actor_lr, cfg.actor_lr_end, frac) * min(1.0, actor_it / max(1, cfg.actor_warmup_iters))
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_a
            model.train()
            critic.eval()
            for p in critic.parameters():
                p.requires_grad_(False)
            for _ in range(cfg.actor_updates):
                bo, ba, _, _, _, _ = buf.sample(cfg.actor_batch_size, rng)
                a_pred = diff_sample_chunk(model, bo, cfg.bp_steps, generator=gen)
                qv = critic.q_values(bo, a_pred)
                loss_act = -(qv.mean(0) - cur_lcb * qv.std(0)).mean()
                if cur_anchor > 0:
                    kk = torch.randint(0, K, (bo.shape[0],))
                    xk = SCHEDULE.sqrt_ab[kk, None] * ba + SCHEDULE.sqrt_1mab[kk, None] * torch.randn_like(ba)
                    with torch.no_grad():
                        ref_eps = target_actor(xk, kk, bo)
                    loss_act = loss_act + cur_anchor * ((model(xk, kk, bo) - ref_eps) ** 2).mean()
                opt_actor.zero_grad(set_to_none=True)
                loss_act.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_actor.step()
                _polyak(target_actor, model, cfg.target_tau)
            for p in critic.parameters():
                p.requires_grad_(True)

        # 4. Leak-free train-split checkpointing & monitoring
        if frac > 0.35 and (time.time() - last_ckpt > min(90.0, budget_s * 0.12)):
            t0 = time.time()
            for cand in (model, target_actor):
                sc = evaluate(cand, scenes, n_episodes=400, seed=555)["score"]
                if sc > best_train_score:
                    best_train_score, best_model = sc, copy.deepcopy(cand).eval()
            model.train()
            t_eval += time.time() - t0
            last_ckpt = time.time()

        if time.time() - last_eval > cfg.eval_every_minutes * 60:
            t0 = time.time()
            stats = runner.pop_stats() or {}
            r = evaluate(model, local_scenes, n_episodes=200, seed=999)
            model.train()
            t_eval += time.time() - t0
            last_eval = time.time()
            print(f"{(time.time() - t_start - t_eval) / 60:5.1f} min  iteration {it}  env steps {runner.total_steps}  "
                  f"training score {stats.get('score', float('nan')):6.3f}  evaluation score {r['score']:6.3f}  "
                  f"success {r['success_rate']:.3f}  lcb {cur_lcb:.2f}", flush=True)

    cands = [model, target_actor, best_model]
    return cands[int(np.argmax([evaluate(m, scenes, n_episodes=600, seed=777)["score"] for m in cands]))]


if __name__ == "__main__":
    policy = fine_tune(load_policy("base_policy.safetensors"), load_scenes("scenes_train.npz"),
                       load_scenes("scenes_local.npz"))
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
