"""PAI Task 4 Solution: Distributional First-Order Diffusion RL (C51-NCDPO).

Instead of on-policy DPPO (which suffers from min_std > 0 train/eval mismatch and slow
0th-order exploration out of the demonstrator's v <= 1.5 speed limit), this solution
fine-tunes the pretrained DDPM denoiser with an off-policy distributional actor-critic:

1. Exact-Sampler First-Order Policy Gradient (`diff_sample_chunk`):
   Differentiates -Q(o, a^0_theta) directly through the last `bp_steps = 7` denoising steps
   of the exact official DDPM sampler (min_std = 0.0 -> zero train/eval noise mismatch).
2. C51 Distributional Q-Ensemble (`C51EnsembleQ`, 3 critics, 51 atoms on [0, 1]):
   Models the full bimodal return distribution ({0 crash} vs {~0.65 fast arrival}) with
   exact categorical Bellman projection and cross-entropy loss, avoiding L1/Huber median bias
   that blinds scalar critics to rare 5-20% obstacle crashes.
3. Fast CPU Vectorization & Data Efficiency:
   - Batched `torch.bmm` ensemble forward/backward (1.43x speedup).
   - Super-batched `target_actor` sampling across critic updates (2.69x speedup).
   - 4-chunk (16-step) n-step TD targets + exact arena Y-reflection symmetry (y -> 10 - y).
4. Safe Policy Improvement:
   - Conservative min-head Bellman target + annealed epistemic LCB (mean - beta * std).
   - Mirror-Descent score-matching anchor toward the Polyak EMA actor (`target_actor`).
   - Leak-free checkpoint selection evaluated strictly on `scenes_train`.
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

# Set to True to generate extended_evaluation.pdf when running checker_client.py.
ENABLE_EXTENDED_ANALYSIS = False


class Config:
    budget_minutes = 15.0       # 15 min solo M4 Pro (~10M env steps, well under 30 min)
    gamma = 0.99                # discount factor per environment step
    n_envs = 128                # parallel environments
    n_chunks = 8                # chunks per env per iteration (1024 chunks/iter)
    n_step = 4                  # 4-chunk (= 16 env steps) n-step TD horizon
    buffer_size = 200000        # sliding online replay capacity (includes Y-flipped twins)

    # C51 Distributional Q-Ensemble
    n_critics = 3
    n_atoms = 51                # support [0.0, 1.0], spacing 0.02
    critic_hidden = 256
    critic_updates = 12         # 2:1 critic-to-actor update ratio
    actor_updates = 6
    batch_size = 256
    actor_batch_size = 256

    # Optimization & schedules
    bp_steps = 7                # differentiable DDPM steps k = 6..0 (exact min_std = 0)
    actor_lr = 2.8e-4
    actor_lr_end = 5.0e-6
    actor_warmup_iters = 15
    critic_lr = 1.4e-3
    critic_lr_end = 1.5e-4
    critic_warmup = 12          # fit C51 crash boundaries before updating actor
    target_tau = 0.015          # Polyak EMA rate for target actor & target critic

    # Safety conservatism, Mirror-Descent trust anchor, and exploration
    lcb_beta_start = 0.80       # mean - beta * std epistemic penalty
    lcb_beta_end = 0.22
    anchor_weight_start = 0.12  # diffusion score-matching anchor to EMA actor
    anchor_weight_end = 0.010
    explore_std_start = 0.18    # decaying correlated chunk exploration jitter
    explore_std_end = 0.005

    eval_every_minutes = 2.0
    num_threads = 4             # optimal CPU thread count (avoids small-MLP sync overhead)
    seed = 1


# ---------------------------------------------------------------------------
# Symmetry Augmentation & Critic Features (training-only; zero eval overhead)
# ---------------------------------------------------------------------------
def flip_y_scenes(scenes):
    """Doubles training scenes using the arena's exact vertical symmetry (y -> 10 - y)."""
    augmented = {}
    for key in ("start", "goal", "centers", "radii"):
        arr = scenes[key]
        flipped = arr.copy()
        if key in ("start", "goal"):
            flipped[:, 1] = ARENA - flipped[:, 1]
        elif key == "centers":
            flipped[:, :, 1] = ARENA - flipped[:, :, 1]
        augmented[key] = np.concatenate([arr, flipped], axis=0)
    return augmented


def flip_y_obs(obs):
    """Reflects observations (..., 12) vertically: flips y coordinates and negates v_y."""
    flipped = obs.copy()
    flipped[..., [1, 5, 7, 10]] = ARENA - flipped[..., [1, 5, 7, 10]]
    flipped[..., 3] = -flipped[..., 3]
    return flipped


def flip_y_chunk(action_chunk):
    """Reflects flattened action chunks (..., 8) vertically: negates all a_y entries."""
    flipped = action_chunk.copy()
    flipped[..., 1::2] = -flipped[..., 1::2]
    return flipped


def critic_features(obs):
    """16-dim pure-observation features for the critic: featurize(obs) + goal dist, speed, obstacle clearances."""
    pos, vel, goal = obs[:, 0:2], obs[:, 2:4], obs[:, 4:6]
    obstacles = obs[:, 6:].reshape(-1, N_OBSTACLES, 3)
    dist_to_goal = torch.linalg.norm(goal - pos, dim=-1, keepdim=True) / 10.0
    speed = torch.linalg.norm(vel, dim=-1, keepdim=True) / 3.0
    clearances = (torch.linalg.norm(obstacles[..., :2] - pos[:, None, :], dim=-1) - obstacles[..., 2]) / 5.0
    return torch.cat([featurize(obs), dist_to_goal, speed, clearances], dim=-1)


# ---------------------------------------------------------------------------
# Distributional C51 Q-Ensemble & Differentiable Official DDPM Sampler
# ---------------------------------------------------------------------------
class C51EnsembleQ(nn.Module):
    """Vectorized ensemble of E C51 categorical Q-networks over [0, 1] using torch.bmm."""

    def __init__(self, n_critics=3, hidden=256, n_atoms=51):
        super().__init__()
        self.n_critics = n_critics
        self.hidden = hidden
        self.register_buffer("atoms", torch.linspace(0.0, 1.0, n_atoms))
        dims = [OBS_DIM + 4 + CHUNK_DIM, hidden, hidden, hidden, n_atoms]
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(n_critics, d_in, d_out).uniform_(-d_in ** -0.5, d_in ** -0.5))
            for d_in, d_out in zip(dims[:-1], dims[1:])
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.empty(n_critics, 1, d_out).uniform_(-d_in ** -0.5, d_in ** -0.5))
            for d_in, d_out in zip(dims[:-1], dims[1:])
        ])

    def logits(self, obs, actions_flat):
        """Returns categorical logits of shape (E, B, n_atoms)."""
        inp = torch.cat([critic_features(obs), actions_flat], dim=-1)
        h = inp.unsqueeze(0).expand(self.n_critics, -1, -1)
        for layer in range(3):
            h = F.relu(F.layer_norm(torch.bmm(h, self.weights[layer]) + self.biases[layer], (self.hidden,)))
        return torch.bmm(h, self.weights[3]) + self.biases[3]

    def q_values(self, obs, actions_flat):
        """Returns exact expected Q-values E[R] of shape (E, B)."""
        probs = F.softmax(self.logits(obs, actions_flat), dim=-1)
        return (probs * self.atoms).sum(dim=-1)


def project_c51(rewards, discounts, terminated, next_probs, atoms):
    """Exact C51 categorical Bellman projection onto `atoms` in [0, 1]."""
    n_atoms = atoms.shape[0]
    tz = (rewards[:, None] + discounts[:, None] * (1.0 - terminated[:, None]) * atoms[None, :]).clamp(0.0, 1.0)
    b = tz * (n_atoms - 1)
    lower = b.floor().long().clamp(0, n_atoms - 1)
    upper = b.ceil().long().clamp(0, n_atoms - 1)
    exact_hit = (lower == upper).to(next_probs.dtype)

    projected = torch.zeros_like(next_probs)
    projected.scatter_add_(1, lower, next_probs * (upper.to(next_probs.dtype) - b + exact_hit))
    projected.scatter_add_(1, upper, next_probs * (b - lower.to(next_probs.dtype)))
    return projected


def diff_sample_chunk(model, obs, bp_steps, generator=None):
    """Runs the exact official DDPM chain (min_std = 0) with gradients through the last `bp_steps` steps."""
    B, dev = obs.shape[0], obs.device
    x = torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
    k_grad = min(K, int(bp_steps))

    # Early high-noise steps without autograd (prevents noisy small-alpha Jacobian amplification)
    with torch.no_grad():
        for k in range(K - 1, k_grad - 1, -1):
            kk = torch.full((B,), k, dtype=torch.long, device=dev)
            x = step_mean(model, x, kk, obs) + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)

    # Differentiable denoising steps k = bp_steps - 1 .. 0
    x = x.detach()
    for k in range(k_grad - 1, -1, -1):
        kk = torch.full((B,), k, dtype=torch.long, device=dev)
        mean = step_mean(model, x, kk, obs)
        if k > 0:
            x = mean + step_std(kk)[:, None] * torch.randn(B, CHUNK_DIM, generator=generator).to(dev)
        else:
            x = mean

    # Straight-through clamp matches official eval output while preserving boundary gradients
    return x + (x.clamp(-1.0, 1.0) - x).detach()


# ---------------------------------------------------------------------------
# Replay Buffer & n-Step Return Helpers
# ---------------------------------------------------------------------------
class ReplayBuffer:
    """Fixed-capacity circular numpy buffer storing n-step chunk transitions."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.act = np.zeros((capacity, CHUNK_DIM), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.disc = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)

    def add(self, obs, act, rew, next_obs, disc, term):
        idx = (self.ptr + np.arange(len(obs))) % self.capacity
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.next_obs[idx], self.disc[idx], self.term[idx] = next_obs, disc, term
        self.ptr = (self.ptr + len(obs)) % self.capacity
        self.size = min(self.capacity, self.size + len(obs))

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(self.act[idx]),
            torch.as_tensor(self.rew[idx]),
            torch.as_tensor(self.next_obs[idx]),
            torch.as_tensor(self.disc[idx]),
            torch.as_tensor(self.term[idx]),
        )


def compute_nstep_transitions(obs, act, rew, next_obs, disc, term, done, n_step):
    """Aggregates (T, N) chunk rollouts into exact n-chunk transitions respecting episode boundaries."""
    T, N = rew.shape
    rew_n = np.zeros_like(rew)
    disc_n = np.ones_like(disc)
    term_n = np.zeros_like(term)
    nobs_n = np.zeros_like(next_obs)

    for t in range(T):
        r_acc = np.zeros(N, dtype=np.float64)
        d_acc = np.ones(N, dtype=np.float64)
        stopped = np.zeros(N, dtype=bool)
        fin_term = np.zeros(N, dtype=np.float64)
        fin_nobs = next_obs[t].copy()
        for tt in range(t, min(T, t + n_step)):
            active = ~stopped
            if not active.any():
                break
            r_acc = np.where(active, r_acc + d_acc * rew[tt], r_acc)
            d_acc = np.where(active, d_acc * disc[tt], d_acc)
            fin_nobs = np.where(active[:, None], next_obs[tt], fin_nobs)
            fin_term = np.where(active, term[tt], fin_term)
            stopped |= done[tt] > 0.5
        rew_n[t], disc_n[t], term_n[t], nobs_n[t] = r_acc, d_acc, fin_term, fin_nobs

    return (
        obs.reshape(-1, OBS_DIM).astype(np.float32),
        act.reshape(-1, CHUNK_DIM).astype(np.float32),
        rew_n.reshape(-1).astype(np.float32),
        nobs_n.reshape(-1, OBS_DIM).astype(np.float32),
        disc_n.reshape(-1).astype(np.float32),
        term_n.reshape(-1).astype(np.float32),
    )


def _cosine_schedule(start, end, frac):
    frac = max(0.0, min(1.0, float(frac)))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def _polyak_update(target, source, tau):
    for p_targ, p_src in zip(target.parameters(), source.parameters()):
        p_targ.mul_(1.0 - tau).add_(p_src, alpha=tau)


# ---------------------------------------------------------------------------
# Main Training Loop (Checker Entrypoint)
# ---------------------------------------------------------------------------
def fine_tune(model, scenes, local_scenes, cfg=Config):
    """Fine-tunes `model` on `scenes` and returns a `Denoiser`. `local_scenes` is for monitoring only."""
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 3)

    target_actor = copy.deepcopy(model).eval()
    best_model = copy.deepcopy(model).eval()
    best_train_score = -1.0

    critic = C51EnsembleQ(cfg.n_critics, cfg.critic_hidden, cfg.n_atoms)
    target_critic = copy.deepcopy(critic).eval()

    runner = ChunkRunner(cfg.n_envs, flip_y_scenes(scenes), cfg.gamma, seed=cfg.seed + 1)
    replay = ReplayBuffer(cfg.buffer_size)
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)

    budget_s = cfg.budget_minutes * 60.0
    t_start = time.time()
    t_eval = 0.0
    last_eval = time.time()
    last_ckpt = time.time()
    it, actor_it = 0, 0
    T, N = cfg.n_chunks, cfg.n_envs

    while True:
        elapsed = time.time() - t_start - t_eval
        if elapsed >= budget_s:
            break
        frac = min(1.0, elapsed / max(budget_s, 1e-6))
        it += 1

        cur_exp = _cosine_schedule(cfg.explore_std_start, cfg.explore_std_end, frac)
        cur_lcb = _cosine_schedule(cfg.lcb_beta_start, cfg.lcb_beta_end, frac)
        cur_anchor = _cosine_schedule(cfg.anchor_weight_start, cfg.anchor_weight_end, frac)
        for pg in opt_critic.param_groups:
            pg["lr"] = _cosine_schedule(cfg.critic_lr, cfg.critic_lr_end, frac)

        # ---- 1. Online Rollout (official DDPM + correlated chunk exploration) ----
        obs_b = np.zeros((T, N, OBS_DIM), dtype=np.float32)
        nobs_b = np.zeros_like(obs_b)
        act_b = np.zeros((T, N, CHUNK_DIM), dtype=np.float32)
        rew_b, disc_b, term_b, done_b = (np.zeros((T, N)) for _ in range(4))

        model.eval()
        with torch.inference_mode():
            for t in range(T):
                a_clean = sample_actions(model, torch.as_tensor(runner.obs), generator=gen).reshape(N, CHUNK_DIM)
                if cur_exp > 0:
                    # Mix per-step + chunk-constant jitter so velocity exploration doesn't cancel out
                    z_step = torch.randn(N, CHUNK_DIM, generator=gen) * (0.7 * cur_exp)
                    z_const = torch.randn(N, 1, ACT_DIM, generator=gen).expand(N, H, ACT_DIM).reshape(N, CHUNK_DIM) * (0.7 * cur_exp)
                    a_exec = (a_clean + z_step + z_const).clamp(-1.0, 1.0)
                else:
                    a_exec = a_clean
                tr = runner.step(a_exec.reshape(N, H, ACT_DIM).numpy())
                obs_b[t], nobs_b[t], act_b[t] = tr["obs"], tr["next_obs"], a_exec.numpy()
                rew_b[t], disc_b[t], term_b[t], done_b[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]

        o_n, a_n, r_n, no_n, d_n, te_n = compute_nstep_transitions(
            obs_b, act_b, rew_b, nobs_b, disc_b, term_b, done_b, cfg.n_step
        )
        replay.add(o_n, a_n, r_n, no_n, d_n, te_n)
        replay.add(flip_y_obs(o_n), flip_y_chunk(a_n), r_n, flip_y_obs(no_n), d_n, te_n)

        # ---- 2. Super-Batched C51 Distributional Critic Updates ----
        critic.train()
        n_critic_steps = cfg.critic_updates * (2 if it <= cfg.critic_warmup else 1)
        super_batch = n_critic_steps * cfg.batch_size
        s_obs, s_act, s_rew, s_nobs, s_disc, s_term = replay.sample(super_batch, rng)

        with torch.no_grad():
            alive = s_term < 0.5
            next_probs = torch.zeros(super_batch, cfg.n_atoms)
            next_probs[:, 0] = 1.0
            if alive.any():
                nobs_alive = s_nobs[alive]
                next_act = sample_actions(target_actor, nobs_alive, generator=gen).reshape(-1, CHUNK_DIM)
                targ_probs_all = F.softmax(target_critic.logits(nobs_alive, next_act), dim=-1)
                targ_q = (targ_probs_all * target_critic.atoms).sum(dim=-1)
                # Conservative target: choose the distribution of the lowest-Q ensemble head
                min_head = targ_q.argmin(dim=0)
                next_probs[alive] = targ_probs_all[min_head, torch.arange(len(nobs_alive))]
            target_probs = project_c51(s_rew, s_disc, s_term, next_probs, critic.atoms)

        for step_c in range(n_critic_steps):
            sl = slice(step_c * cfg.batch_size, (step_c + 1) * cfg.batch_size)
            log_probs = F.log_softmax(critic.logits(s_obs[sl], s_act[sl]), dim=-1)
            loss_q = -(target_probs[None, sl] * log_probs).sum(dim=-1).mean()
            opt_critic.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_critic.step()
            _polyak_update(target_critic, critic, cfg.target_tau)

        # ---- 3. First-Order DDPM Actor Updates + Mirror-Descent EMA Anchor ----
        if it > cfg.critic_warmup:
            actor_it += 1
            lr_actor = _cosine_schedule(cfg.actor_lr, cfg.actor_lr_end, frac) * min(
                1.0, actor_it / max(1, cfg.actor_warmup_iters)
            )
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_actor

            model.train()
            critic.eval()
            for p in critic.parameters():
                p.requires_grad_(False)

            for _ in range(cfg.actor_updates):
                bo, ba, _, _, _, _ = replay.sample(cfg.actor_batch_size, rng)
                a_pred = diff_sample_chunk(model, bo, cfg.bp_steps, generator=gen)
                q_vals = critic.q_values(bo, a_pred)
                loss_actor = -(q_vals.mean(dim=0) - cur_lcb * q_vals.std(dim=0)).mean()

                if cur_anchor > 0:
                    kk = torch.randint(0, K, (bo.shape[0],))
                    xk = SCHEDULE.sqrt_ab[kk, None] * ba + SCHEDULE.sqrt_1mab[kk, None] * torch.randn_like(ba)
                    with torch.no_grad():
                        ref_eps = target_actor(xk, kk, bo)
                    loss_actor = loss_actor + cur_anchor * ((model(xk, kk, bo) - ref_eps) ** 2).mean()

                opt_actor.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_actor.step()
                _polyak_update(target_actor, model, cfg.target_tau)

            for p in critic.parameters():
                p.requires_grad_(True)

        # ---- 4. Leak-Free Train-Split Checkpointing & Monitoring ----
        if frac > 0.30 and (time.time() - last_ckpt > min(90.0, budget_s * 0.12)):
            t0 = time.time()
            for cand in (model, target_actor):
                sc = evaluate(cand, scenes, n_episodes=500, seed=555)["score"]
                if sc > best_train_score:
                    best_train_score = sc
                    best_model = copy.deepcopy(cand).eval()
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
                f"success {r['success_rate']:.3f}  lcb {cur_lcb:.2f}",
                flush=True,
            )

    # Final leak-free selection strictly on training scenes
    candidates = [model, target_actor, best_model]
    train_scores = [evaluate(m, scenes, n_episodes=800, seed=777)["score"] for m in candidates]
    return candidates[int(np.argmax(train_scores))]


# This block lets you run your training outside of Docker. The checker does not use it.
if __name__ == "__main__":
    policy = fine_tune(
        load_policy("base_policy.safetensors"),
        load_scenes("scenes_train.npz"),
        load_scenes("scenes_local.npz"),
    )
    save_policy(policy, "finetuned_policy.safetensors")
    print(evaluate(policy, load_scenes("scenes_local.npz")))
