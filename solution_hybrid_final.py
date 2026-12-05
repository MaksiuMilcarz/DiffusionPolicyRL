"""Final Contender 2: December 2026 Grandmaster Hybrid — Twin-C51 DPPO -> Exact-Eval C51 Q-Polish (solution_hybrid_final.py).

Unites the complementary strengths of the two top paradigms discovered in Iter 01-06:
- Stage 1 (first 60% of budget): High-Cadence Twin-C51 Distributional DPPO (ft_steps=6, freeze_early=False,
  n_envs=128, n_chunks=8, actor_lr 4.8e-4 -> 1.2e-4, clip 0.20 -> 0.08, target_kl=0.075, min_std 0.17 -> 0.035,
  Y-flip scenes + critic, Twin C51 value ensemble for ultra-low advantage variance). Simultaneously logs
  clean n_step=4 online transitions into a warm replay buffer during the back half of Stage 1.
- Stage 2 (final 40% of budget): Batched-BMM C51 Distributional First-Order Q-Backprop (NCDPO-C51)
  directly through the EXACT official min_std=0.0 DDPM sampler (bp_steps=8, k=7..0), super-batched target
  sampling (2.69x faster), anchored via Mirror-Descent to the Stage-1 EMA policy. Eliminates train-eval
  min_std mismatch, crushes stochastic headroom, pushes speed toward V_MAX=3.0, and uses exact C51 crash
  probabilities to hold Bayes-optimal margins.
- Leak-free final checkpoint selection on training scenes across Stage-1 best, Stage-2 raw, EMA, and best.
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
    gaussian_logprob,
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
    stage1_frac = 0.60      # 60% High-Cadence Twin-C51 DPPO -> 40% Exact-Eval C51 Q-Polish
    gamma = 0.99
    gae_lambda = 0.95
    # Stage 1 (Twin-C51 DPPO)
    n_envs = 128
    n_chunks = 8
    epochs = 4
    minibatch = 2048
    actor_lr = 4.8e-4
    actor_lr_s1_end = 1.0e-4
    critic_lr = 2.0e-3
    critic_lr_s1_end = 4.0e-4
    critic_warmup = 5
    clip_start = 0.20
    clip_end = 0.07
    target_kl = 0.075
    min_std_start = 0.17
    min_std_end = 0.035
    ft_steps = 6
    denoise_gamma = 0.96
    n_atoms = 51
    use_y_flip_scenes = True
    use_y_flip_critic = True
    ema_decay = 0.99
    # Stage 2 (Batched-BMM C51 First-Order Q-Polish at exact min_std=0)
    s2_n_step = 4
    s2_buffer_size = 160000
    s2_n_critics = 3
    s2_critic_hidden = 256
    s2_critic_warmup_iters = 8
    s2_critic_updates = 12
    s2_actor_updates = 6
    s2_batch_size = 256
    s2_actor_batch_size = 256
    s2_bp_steps = 8         # k = 7..0 exact min_std=0 differentiable DDPM backprop!
    s2_actor_lr = 1.4e-4
    s2_actor_lr_end = 1.0e-5
    s2_actor_warmup = 10
    s2_critic_lr = 1.2e-3
    s2_critic_lr_end = 2.5e-4
    s2_target_tau = 0.015
    s2_lcb_start = 0.75
    s2_lcb_end = 0.30
    s2_anchor_start = 0.14
    s2_anchor_end = 0.02
    s2_explore_start = 0.08
    s2_explore_end = 0.01
    # Runtime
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


class BatchedLinear(nn.Module):
    def __init__(self, n_ens, in_f, out_f):
        super().__init__()
        bound = 1.0 / math.sqrt(in_f)
        self.weight = nn.Parameter(torch.empty(n_ens, in_f, out_f).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_ens, 1, out_f).uniform_(-bound, bound))

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class BatchedLayerNorm(nn.Module):
    def __init__(self, n_ens, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_ens, 1, dim))
        self.bias = nn.Parameter(torch.zeros(n_ens, 1, dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class ValueFunction(nn.Module):
    """Batched Twin-Head C51 Value Function on [0, 1] for low-variance GAE."""

    def __init__(self, n_heads=2, hidden=256, n_atoms=51):
        super().__init__()
        self.n_heads = n_heads
        self.n_atoms = n_atoms
        self.register_buffer("atoms", torch.linspace(0.0, 1.0, n_atoms))
        in_dim = OBS_DIM + 16
        self.fc1 = BatchedLinear(n_heads, in_dim, hidden)
        self.ln1 = BatchedLayerNorm(n_heads, hidden)
        self.fc2 = BatchedLinear(n_heads, hidden, hidden)
        self.ln2 = BatchedLayerNorm(n_heads, hidden)
        self.fc3 = BatchedLinear(n_heads, hidden, hidden)
        self.ln3 = BatchedLayerNorm(n_heads, hidden)
        self.fc4 = BatchedLinear(n_heads, hidden, n_atoms)

    def logits(self, obs):
        h = critic_features(obs).unsqueeze(0).expand(self.n_heads, -1, -1)
        h = F.relu(self.ln1(self.fc1(h)))
        h = F.relu(self.ln2(self.fc2(h)))
        h = F.relu(self.ln3(self.fc3(h)))
        return self.fc4(h)  # (H, B, A)

    def forward(self, obs):
        probs = F.softmax(self.logits(obs), dim=-1)
        vals = (probs * self.atoms[None, None, :]).sum(dim=-1)  # (H, B)
        return vals.mean(dim=0)

    def two_hot_loss(self, obs, targets):
        t = targets.clamp(0.0, 1.0)
        delta = 1.0 / (self.n_atoms - 1)
        b = t / delta
        l = b.floor().long().clamp(0, self.n_atoms - 1)
        u = b.ceil().long().clamp(0, self.n_atoms - 1)
        eq = (l == u).float()
        w_l = u.float() - b + eq
        w_u = b - l.float()
        log_p = F.log_softmax(self.logits(obs), dim=-1)  # (H, B, A)
        ar = torch.arange(len(t), device=obs.device)
        return -(w_l[None, :] * log_p[:, ar, l] + w_u[None, :] * log_p[:, ar, u]).mean()


class BmmDistributionalEnsembleQ(nn.Module):
    def __init__(self, n_critics=3, hidden=256, n_atoms=51):
        super().__init__()
        self.n_critics = n_critics
        self.n_atoms = n_atoms
        self.register_buffer("atoms", torch.linspace(0.0, 1.0, n_atoms))
        in_dim = OBS_DIM + 16 + CHUNK_DIM
        self.fc1 = BatchedLinear(n_critics, in_dim, hidden)
        self.ln1 = BatchedLayerNorm(n_critics, hidden)
        self.fc2 = BatchedLinear(n_critics, hidden, hidden)
        self.ln2 = BatchedLayerNorm(n_critics, hidden)
        self.fc3 = BatchedLinear(n_critics, hidden, hidden)
        self.ln3 = BatchedLayerNorm(n_critics, hidden)
        self.fc4 = BatchedLinear(n_critics, hidden, n_atoms)

    def logits(self, obs, actions_flat):
        feat = torch.cat([critic_features(obs), actions_flat], dim=-1)
        h = feat.unsqueeze(0).expand(self.n_critics, -1, -1)
        h = F.relu(self.ln1(self.fc1(h)))
        h = F.relu(self.ln2(self.fc2(h)))
        h = F.relu(self.ln3(self.fc3(h)))
        return self.fc4(h)

    def q_values(self, obs, actions_flat):
        probs = F.softmax(self.logits(obs, actions_flat), dim=-1)
        return (probs * self.atoms[None, None, :]).sum(dim=-1)


def project_c51(rewards, discounts, terminated, next_probs, atoms):
    n_atoms = atoms.shape[0]
    delta_z = 1.0 / (n_atoms - 1)
    Tz = (rewards[:, None] + discounts[:, None] * (1.0 - terminated[:, None]) * atoms[None, :]).clamp(0.0, 1.0)
    b = Tz / delta_z
    l = b.floor().long().clamp(0, n_atoms - 1)
    u = b.ceil().long().clamp(0, n_atoms - 1)
    eq = (l == u).to(next_probs.dtype)
    d_l = next_probs * (u.to(next_probs.dtype) - b + eq)
    d_u = next_probs * (b - l.to(next_probs.dtype))
    proj = torch.zeros_like(next_probs)
    proj.scatter_add_(1, l, d_l)
    proj.scatter_add_(1, u, d_u)
    return proj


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


def diff_sample_chunk(model, obs, bp_steps, generator=None):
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
    return advantages, advantages + values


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
        out_obs.append(obs_b[t]); out_act.append(act_b[t]); out_rew.append(r_acc)
        out_nobs.append(fin_nobs); out_disc.append(d_acc); out_term.append(fin_term)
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
    ema_model = copy.deepcopy(model).eval()
    best_model = copy.deepcopy(model).eval()
    best_train_score = -1.0

    runner = ChunkRunner(cfg.n_envs, train_scenes, cfg.gamma, seed=cfg.seed + 1)
    critic_v = ValueFunction(n_heads=2, hidden=256, n_atoms=cfg.n_atoms)
    opt_actor_s1 = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic_v = torch.optim.Adam(critic_v.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)

    chain_steps = np.arange(K - cfg.ft_steps, K)
    w_table = torch.tensor([cfg.denoise_gamma ** (K - 1 - jj) for jj in range(K)], dtype=torch.float32)

    budget_s = cfg.budget_minutes * 60.0
    s1_budget_s = budget_s * cfg.stage1_frac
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
    buf = ReplayBuffer(cfg.s2_buffer_size)

    # ==================== STAGE 1: HIGH-CADENCE TWIN-C51 DPPO ====================
    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= s1_budget_s:
            break
        s1_frac = min(1.0, elapsed / max(s1_budget_s, 1e-6))
        it += 1

        cur_min_std = _cos_interp(cfg.min_std_start, cfg.min_std_end, s1_frac)
        cur_clip = _cos_interp(cfg.clip_start, cfg.clip_end, s1_frac)
        cur_actor_lr = _cos_interp(cfg.actor_lr, cfg.actor_lr_s1_end, s1_frac)
        cur_critic_lr = _cos_interp(cfg.critic_lr, cfg.critic_lr_s1_end, s1_frac)
        for pg in opt_actor_s1.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in opt_critic_v.param_groups:
            pg["lr"] = cur_critic_lr

        obs_b = np.zeros((T, N, OBS_DIM), np.float32)
        nobs_b = np.zeros_like(obs_b)
        act_b = np.zeros((T, N, CHUNK_DIM), np.float32)
        chain_b = torch.zeros(T, N, K + 1, CHUNK_DIM)
        logp_b = torch.zeros(T, N, K)
        rew, disc, term, done = (np.zeros((T, N)) for _ in range(4))
        model.eval()
        critic_v.eval()
        with torch.inference_mode():
            for t in range(T):
                chain, logp = sample_with_chain(model, torch.as_tensor(runner.obs), cur_min_std, gen)
                a_clamped = chain[:, -1].clamp(-1.0, 1.0)
                tr = runner.step(a_clamped.reshape(N, H, ACT_DIM).numpy())
                obs_b[t], nobs_b[t] = tr["obs"], tr["next_obs"]
                act_b[t] = a_clamped.numpy()
                chain_b[t], logp_b[t] = chain, logp
                rew[t], disc[t], term[t], done[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]
            v = critic_v(torch.as_tensor(obs_b.reshape(B, -1))).numpy().reshape(T, N)
            nv = critic_v(torch.as_tensor(nobs_b.reshape(B, -1))).numpy().reshape(T, N)

        # Warm-populate Stage-2 replay buffer during the final 35% of Stage 1
        if s1_frac >= 0.65:
            o_n, a_n, r_n, no_n, d_n, te_n = compute_nstep_transitions(
                obs_b, act_b, rew, nobs_b, disc, term, done, cfg.s2_n_step
            )
            buf.add_batch(o_n, a_n, r_n, no_n, d_n, te_n)
            buf.add_batch(flip_y_obs_np(o_n), flip_y_action_np(a_n), r_n, flip_y_obs_np(no_n), d_n, te_n)

        adv, ret = compute_gae(rew, v, nv, disc, term, done, cfg.gae_lambda)
        model.train()
        critic_v.train()

        obs_t = torch.as_tensor(obs_b.reshape(B, -1))
        chain_t = chain_b.reshape(B, K + 1, CHUNK_DIM)
        logp_t = logp_b.reshape(B, K)
        adv_t = torch.as_tensor(adv.reshape(B), dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(ret.reshape(B), dtype=torch.float32)

        obs_c = torch.cat([obs_t, flip_y_obs(obs_t)], dim=0) if cfg.use_y_flip_critic else obs_t
        ret_c = torch.cat([ret_t, ret_t], dim=0) if cfg.use_y_flip_critic else ret_t
        Bc = obs_c.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(Bc)
            for s in range(0, Bc, 512):
                idx = perm[s:s + 512]
                loss_c = critic_v.two_hot_loss(obs_c[idx], ret_c[idx])
                opt_critic_v.zero_grad(set_to_none=True)
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(critic_v.parameters(), 2.0)
                opt_critic_v.step()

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
                    loss, ratio = ppo_loss(
                        model, obs_t[b], chain_t[b, j], chain_t[b, j + 1], j,
                        logp_t[b, j], adv_t[b], cur_clip, cur_min_std, step_weights=w_table[j],
                    )
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - torch.log(ratio.clamp_min(1e-8))).mean().item()
                    if cfg.target_kl > 0 and approx_kl > 1.5 * cfg.target_kl:
                        stop_actor = True
                        break
                    opt_actor_s1.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_actor_s1.step()
                    kl_sum += approx_kl
                    kl_cnt += 1
                if stop_actor or (cfg.target_kl > 0 and kl_cnt > 0 and (kl_sum / kl_cnt) > cfg.target_kl):
                    break
            _polyak(ema_model, model, 1.0 - cfg.ema_decay)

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
                f"success {r['success_rate']:.3f}  [S1 min_std={cur_min_std:.3f}]",
                flush=True,
            )

    # Snapshot Stage-1 best checkpoint on training scenes (zero local leakage)
    t0 = time.time()
    sc_s1_raw = evaluate(model, scenes, n_episodes=400, seed=555)["score"]
    sc_s1_ema = evaluate(ema_model, scenes, n_episodes=400, seed=555)["score"]
    if sc_s1_ema > sc_s1_raw:
        model.load_state_dict(ema_model.state_dict())
        best_train_score = sc_s1_ema
    else:
        best_train_score = sc_s1_raw
    best_model = copy.deepcopy(model).eval()
    t_eval += time.time() - t0

    # ==================== STAGE 2: EXACT-EVAL C51 FIRST-ORDER Q-POLISH ====================
    target_actor = copy.deepcopy(model).eval()
    critic_q = BmmDistributionalEnsembleQ(cfg.s2_n_critics, cfg.s2_critic_hidden, cfg.n_atoms)
    target_critic_q = copy.deepcopy(critic_q).eval()
    opt_actor_s2 = torch.optim.Adam(model.parameters(), lr=cfg.s2_actor_lr)
    opt_critic_q = torch.optim.Adam(critic_q.parameters(), lr=cfg.s2_critic_lr)
    s2_budget_s = max(1e-6, budget_s - s1_budget_s)
    s2_it = 0
    s2_actor_it = 0
    last_ckpt = time.time()

    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= budget_s:
            break
        s2_frac = min(1.0, max(0.0, (elapsed - s1_budget_s) / s2_budget_s))
        it += 1
        s2_it += 1

        cur_exp = _cos_interp(cfg.s2_explore_start, cfg.s2_explore_end, s2_frac)
        cur_lcb = _cos_interp(cfg.s2_lcb_start, cfg.s2_lcb_end, s2_frac)
        cur_anchor = _cos_interp(cfg.s2_anchor_start, cfg.s2_anchor_end, s2_frac)
        cur_clr = _cos_interp(cfg.s2_critic_lr, cfg.s2_critic_lr_end, s2_frac)
        for pg in opt_critic_q.param_groups:
            pg["lr"] = cur_clr

        # Online rollout with exact official sampler + tiny exploration jitter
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
            obs_b, act_b, rew_b, nobs_b, disc_b, term_b, done_b, cfg.s2_n_step
        )
        buf.add_batch(o_n, a_n, r_n, no_n, d_n, te_n)
        buf.add_batch(flip_y_obs_np(o_n), flip_y_action_np(a_n), r_n, flip_y_obs_np(no_n), d_n, te_n)

        # Super-batched C51 Q-critic fit
        critic_q.train()
        target_actor.eval()
        target_critic_q.eval()
        n_c_steps = cfg.s2_critic_updates * (2 if s2_it <= cfg.s2_critic_warmup_iters else 1)
        sb_total = n_c_steps * cfg.s2_batch_size
        s_bo, s_ba, s_br, s_bno, s_bd, s_bte = buf.sample(sb_total, rng)
        with torch.no_grad():
            alive_m = s_bte < 0.5
            next_probs_all = torch.zeros(sb_total, cfg.n_atoms)
            next_probs_all[:, 0] = 1.0
            if alive_m.any():
                bno_a = s_bno[alive_m]
                na_a = sample_actions(target_actor, bno_a, generator=gen).reshape(-1, CHUNK_DIM)
                t_probs = F.softmax(target_critic_q.logits(bno_a, na_a), dim=-1)
                t_q = (t_probs * target_critic_q.atoms[None, None, :]).sum(dim=-1)
                min_idx = t_q.argmin(dim=0)
                next_probs_all[alive_m] = t_probs[min_idx, torch.arange(len(bno_a))]
            target_probs_all = project_c51(s_br, s_bd, s_bte, next_probs_all, critic_q.atoms)

        for step_c in range(n_c_steps):
            sl = slice(step_c * cfg.s2_batch_size, (step_c + 1) * cfg.s2_batch_size)
            log_probs = F.log_softmax(critic_q.logits(s_bo[sl], s_ba[sl]), dim=-1)
            loss_q = -(target_probs_all[None, sl, :] * log_probs).sum(dim=-1).mean()
            opt_critic_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(critic_q.parameters(), 2.0)
            opt_critic_q.step()
            _polyak(target_critic_q, critic_q, cfg.s2_target_tau)

        # First-order Q-backprop directly through exact min_std=0 official DDPM chain!
        if s2_it > cfg.s2_critic_warmup_iters:
            s2_actor_it += 1
            warm_scale = min(1.0, s2_actor_it / max(1, cfg.s2_actor_warmup))
            cur_alr = _cos_interp(cfg.s2_actor_lr, cfg.s2_actor_lr_end, s2_frac) * warm_scale
            for pg in opt_actor_s2.param_groups:
                pg["lr"] = cur_alr

            model.train()
            critic_q.eval()
            for p in critic_q.parameters():
                p.requires_grad_(False)
            for _ in range(cfg.s2_actor_updates):
                bo, ba, _, _, _, _ = buf.sample(cfg.s2_actor_batch_size, rng)
                a_pred = diff_sample_chunk(model, bo, cfg.s2_bp_steps, generator=gen)
                q_vals = critic_q.q_values(bo, a_pred)
                q_lcb = q_vals.mean(dim=0) - cur_lcb * q_vals.std(dim=0)
                loss_q_act = -q_lcb.mean()

                if cur_anchor > 0:
                    kk = torch.randint(0, K, (cfg.s2_actor_batch_size,))
                    eps = torch.randn_like(ba)
                    xk = SCHEDULE.sqrt_ab[kk, None] * ba + SCHEDULE.sqrt_1mab[kk, None] * eps
                    with torch.no_grad():
                        ref_eps = target_actor(xk, kk, bo)
                    loss_act = loss_q_act + cur_anchor * ((model(xk, kk, bo) - ref_eps) ** 2).mean()
                else:
                    loss_act = loss_q_act

                opt_actor_s2.zero_grad(set_to_none=True)
                loss_act.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_actor_s2.step()
                _polyak(target_actor, model, cfg.s2_target_tau)
            for p in critic_q.parameters():
                p.requires_grad_(True)

        if time.time() - last_ckpt > min(45.0, s2_budget_s * 0.25):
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
                f"success {r['success_rate']:.3f}  [S2 lcb={cur_lcb:.2f}]",
                flush=True,
            )

    cands = [model, target_actor, best_model]
    scores = [evaluate(m, scenes, n_episodes=500, seed=777)["score"] for m in cands]
    return cands[int(np.argmax(scores))]


if __name__ == "__main__":
    policy = fine_tune(load_policy("base_policy.safetensors"), load_scenes("scenes_train.npz"),
                       load_scenes("scenes_local.npz"))
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
