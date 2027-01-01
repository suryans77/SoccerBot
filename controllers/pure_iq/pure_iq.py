"""
Discrete-Action IQ-Learn (PURE) for a soccer-dribbling robot  (CPU-friendly)
=============================================================================

This is the pure IQ-Learn baseline — identical to train_iq_cql.py in every
way EXCEPT the CQL regularisation term is removed.

Use this to compare against the CQL version:
  Pure IQ-Learn  →  iq_pure_brain_best.pt
  IQ-Learn + CQL →  iq_striker_brain_best.pt

What is removed vs train_iq_cql.py
-------------------------------------
- cql_weight removed from CFG
- CQL term removed from loss:
    REMOVED:  lse = logsumexp(Q(s,·))
    REMOVED:  cql_loss = (lse - Q(s, a_expert)).mean()
    REMOVED:  loss += cql_weight * cql_loss
- cql_loss and Q_spread removed from logs and print

Everything else is identical:
  double-Q networks, soft target updates, alpha auto-tune,
  eval loop, best-checkpoint saving, expert loader, replay buffer.

Action index mapping
---------------------
  0: [-1, -1]   1: [-1,  0]   2: [-1, +1]
  3: [ 0, -1]   4: [ 0,  0]   5: [ 0, +1]
  6: [+1, -1]   7: [+1,  0]   8: [+1, +1]

Seeding
--------
  CFG["seed"] seeds Python, NumPy (which also drives defender spawns) and
  torch. Override it without editing the file by passing the seed as the
  first controller argument (Webots: Robot → controllerArgs ["3"]).
  Save paths contain "{seed}" so runs with different seeds don't
  overwrite each other.

Checkpoint selection
---------------------
  Every eval_interval steps the greedy policy plays eval_episodes episodes
  on FIXED validation seeds (eval_seed_base + i). The best checkpoint is
  the one with the most goals; average reward only breaks ties. The
  validation seeds (5001+) are deliberately different from play_IQ's test
  seeds (1001-1100) so the final 100-episode test stays unbiased.
  The global NumPy RNG state is saved and restored around evaluation so
  evaluation does not change the training run's random stream.

Expert data
------------
  expert_path may be one file or a list of files (e.g. the original
  demos plus DAgger rounds). Each file is processed on its own, so
  next_obs never crosses a file boundary. If transitions carry
  "next_obs"/"terminal" keys (DAgger data) those are used directly;
  otherwise next_obs is rebuilt by shifting within the file and "done"
  marks terminal frames, exactly as before.

  obs_version must match the data: 1 for data recorded with the default
  15-dim observation, 2 for data recorded with StrikerRLEnv(obs_version=2).

Dependencies
------------
    pip install torch numpy gymnasium
"""

from __future__ import annotations

import pickle
import random
import sys
import time
import warnings
from copy import deepcopy
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(torch.get_num_threads())

# ──────────────────────────────────────────────────────────────────────────────
# Discrete action set
# ──────────────────────────────────────────────────────────────────────────────

ACTION_SET = np.array([
    [-1., -1.], [-1.,  0.], [-1., +1.],
    [ 0., -1.], [ 0.,  0.], [ 0., +1.],
    [+1., -1.], [+1.,  0.], [+1., +1.],
], dtype=np.float32)

N_ACTIONS = len(ACTION_SET)


def action_to_index(action: np.ndarray) -> int:
    dists = np.linalg.norm(ACTION_SET - np.array(action, dtype=np.float32), axis=1)
    return int(np.argmin(dists))


def index_to_action(idx: int) -> np.ndarray:
    return ACTION_SET[idx].copy()


# ──────────────────────────────────────────────────────────────────────────────
# Config  (cql_weight removed — only difference from train_iq_cql.py)
# ──────────────────────────────────────────────────────────────────────────────

CFG = dict(
    expert_path         = "full_data_raw.pkl",    # str or list of str
    obs_version         = 1,                      # must match the expert data
    seed                = 0,                      # overridden by controller arg 1
    save_path           = "full_pureIQ_s{seed}.pt",
    save_path_best      = "full_pureIQ_s{seed}_best.pt",
    eval_episodes       = 30,                     # fixed validation seeds per eval
    eval_seed_base      = 5000,                   # val seeds = 5001..5000+eval_episodes
    total_timesteps     = 100_000,
    batch_size          = 256,
    hidden              = [256, 256],
    lr_q                = 3e-4,
    gamma               = 0.99,
    alpha               = 0.1,
    learn_alpha         = True,
    target_entropy      = -np.log(1.0 / N_ACTIONS) * 0.5,
    iq_reg              = 1e-4,
    q_updates_per_step  = 1,
    tau                 = 0.005,
    warmup_steps        = 1_000,
    buffer_size         = 50_000,
    eval_interval       = 5_000,
    log_window          = 500,
)

# ──────────────────────────────────────────────────────────────────────────────
# Seeding
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)      # also drives defender spawns in StrikerRLEnv
    torch.manual_seed(seed)


def resolve_seed() -> int:
    """Seed from the first controller argument if given, else CFG['seed']."""
    if len(sys.argv) > 1:
        try:
            return int(sys.argv[1])
        except ValueError:
            warnings.warn(f"Ignoring non-integer controller arg {sys.argv[1]!r}")
    return CFG["seed"]


# ──────────────────────────────────────────────────────────────────────────────
# Replay buffer
# ──────────────────────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.cap   = capacity
        self.ptr   = 0
        self.size  = 0
        self.obs   = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.acts  = np.zeros( capacity,           dtype=np.int64)
        self.nobs  = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1),       dtype=np.float32)

    def add(self, obs, act_idx: int, nobs, terminated: bool):
        self.obs  [self.ptr] = obs
        self.acts [self.ptr] = act_idx
        self.nobs [self.ptr] = nobs
        self.dones[self.ptr] = float(terminated)
        self.ptr  = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n: int, device: torch.device):
        idx  = np.random.randint(0, self.size, size=n)
        to_t = lambda x: torch.as_tensor(x[idx], device=device)
        return to_t(self.obs), to_t(self.acts), to_t(self.nobs), to_t(self.dones)


# ──────────────────────────────────────────────────────────────────────────────
# Network
# ──────────────────────────────────────────────────────────────────────────────

def _mlp(in_dim: int, out_dim: int, hidden: list[int]) -> nn.Sequential:
    sizes  = [in_dim] + hidden + [out_dim]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DiscreteQNetwork(nn.Module):
    """Q(s) → R^N_ACTIONS   (all action values in one forward pass)"""
    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.net = _mlp(obs_dim, n_actions, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# ──────────────────────────────────────────────────────────────────────────────
# Soft value and policy  (exact — no sampling)
# ──────────────────────────────────────────────────────────────────────────────

def soft_value_exact(q_vals: torch.Tensor, alpha: float) -> torch.Tensor:
    """V(s) = α · logsumexp(Q(s,·) / α)  — shape (batch,)"""
    return alpha * torch.logsumexp(q_vals / alpha, dim=-1)


def policy_probs(q_vals: torch.Tensor, alpha: float) -> torch.Tensor:
    """π(a|s) = softmax(Q(s,·) / α)  — shape (batch, n_actions)"""
    return F.softmax(q_vals / alpha, dim=-1)


def min_q(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return torch.min(q1, q2)


# ──────────────────────────────────────────────────────────────────────────────
# Expert data loader
# ──────────────────────────────────────────────────────────────────────────────

def _load_expert_file(path: str):
    """Load one pickle → (obs, act_idxs, next_obs, dones) as numpy arrays."""
    pkl = Path(path)
    if not pkl.exists():
        raise FileNotFoundError(f"Expert data not found: '{path}'")

    with open(pkl, "rb") as f:
        raw = pickle.load(f)

    print(f"[Expert] File        : {path}")
    print(f"[Expert] Pickle type : {type(raw)}")
    print(f"[Expert] Length      : {len(raw) if hasattr(raw, '__len__') else 'N/A'}")
    if hasattr(raw, '__len__') and len(raw) > 0:
        print(f"[Expert] First item  : {raw[0]}")

    if not hasattr(raw, '__len__') or len(raw) == 0:
        raise ValueError(f"{path} is empty. Re-run record_expert.py.")

    obs      = np.array([d["obs"]    for d in raw], dtype=np.float32)
    act_idxs = np.array([action_to_index(d["action"]) for d in raw], dtype=np.int64)

    # DAgger data stores next_obs and true terminal flags explicitly, because
    # its segments are not contiguous episodes (shifting would be wrong).
    if all("next_obs" in d for d in raw):
        print("[Expert] Using stored 'next_obs' / 'terminal' keys.")
        next_obs = np.array([d["next_obs"] for d in raw], dtype=np.float32)
        dones    = np.array([float(d.get("terminal", d.get("done", False)))
                             for d in raw], dtype=np.float32)
        return obs, act_idxs, next_obs, dones

    if "done" in raw[0]:
        dones = np.array([float(d["done"]) for d in raw], dtype=np.float32)
        print("[Expert] Using stored 'done' key for episode boundaries.")
    elif "episode_id" in raw[0]:
        warnings.warn("[Expert] Inferring boundaries from 'episode_id'.")
        dones = np.zeros(len(raw), dtype=np.float32)
        for i in range(len(raw) - 1):
            if raw[i]["episode_id"] != raw[i + 1]["episode_id"]:
                dones[i] = 1.0
        dones[-1] = 1.0
    else:
        warnings.warn("[Expert] No boundary info — marking only final frame terminal.")
        dones = np.zeros(len(raw), dtype=np.float32)
        dones[-1] = 1.0

    next_obs = np.roll(obs, -1, axis=0)
    next_obs[dones.astype(bool)] = obs[dones.astype(bool)]
    # Never let the last frame of a file wrap around to the first frame
    next_obs[-1] = obs[-1]
    dones[-1]    = 1.0
    return obs, act_idxs, next_obs, dones


def load_expert(paths, device: torch.device):
    if isinstance(paths, (str, Path)):
        paths = [paths]

    parts    = [_load_expert_file(p) for p in paths]
    obs      = np.concatenate([p[0] for p in parts])
    act_idxs = np.concatenate([p[1] for p in parts])
    next_obs = np.concatenate([p[2] for p in parts])
    dones    = np.concatenate([p[3] for p in parts])

    unique, counts = np.unique(act_idxs, return_counts=True)
    print("[Expert] Action distribution:")
    for u, c in zip(unique, counts):
        print(f"         idx {u} {ACTION_SET[u]} : {c} ({100*c/len(obs):.1f}%)")
    print(f"[Expert] {len(obs)} transitions from {len(paths)} file(s)  "
          f"terminal_frames={int(dones.sum())}")

    return (
        torch.as_tensor(obs,            device=device),
        torch.as_tensor(act_idxs,       device=device),
        torch.as_tensor(next_obs,       device=device),
        torch.as_tensor(dones[:, None], device=device),
    )


def sample_expert(e_obs, e_acts, e_nobs, e_dones, n: int):
    idx = torch.randint(len(e_obs), (n,), device=e_obs.device)
    return e_obs[idx], e_acts[idx], e_nobs[idx], e_dones[idx]


# ──────────────────────────────────────────────────────────────────────────────
# Pure IQ-Learn loss  (CQL term removed)
# ──────────────────────────────────────────────────────────────────────────────

def compute_iq_loss(q1, q2, q1_tgt, q2_tgt,
                    e_obs, e_acts, e_nobs, e_dones,
                    p_obs, p_acts, p_nobs, p_dones,
                    alpha, gamma, iq_reg):
    """
    Pure IQ-Learn χ² loss — no CQL term.

    expert_loss : -E_expert[ Q(s,a) - γ·V(s') - V(s) ]
                  Pushes Q up for actions the expert took.

    chi2_loss   :  0.5 · E_policy[ (Q(s,a) - γ·V(s'))² ]
                  χ² penalty — the only thing keeping Q bounded.
                  (CQL version adds logsumexp on top of this.)

    l2_loss     :  iq_reg · E_expert[ Q(s,a)² ]
                  Light L2 to prevent unbounded growth.

    Bellman targets use min(Q1_tgt, Q2_tgt) — double-Q kept.
    """
    def to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.as_tensor(x, dtype=torch.float32)
        return x

    e_obs  = to_tensor(e_obs)
    e_nobs = to_tensor(e_nobs)
    p_obs  = to_tensor(p_obs)
    p_nobs = to_tensor(p_nobs)
    batch  = len(e_acts)

    # ── Bellman targets — min of both target networks ─────────────────
    with torch.no_grad():
        v_e_next = soft_value_exact(min_q(q1_tgt(e_nobs), q2_tgt(e_nobs)), alpha)
        v_e_curr = soft_value_exact(min_q(q1_tgt(e_obs),  q2_tgt(e_obs)),  alpha)
        v_p_next = soft_value_exact(min_q(q1_tgt(p_nobs), q2_tgt(p_nobs)), alpha)

    total_loss = torch.tensor(0.0)
    info = {}

    for qi, q_net in enumerate((q1, q2)):
        q_e_all = q_net(e_obs)                               # (B, 9)
        q_p_all = q_net(p_obs)                               # (B, 9)

        q_e = q_e_all[torch.arange(batch), e_acts]           # expert Q
        q_p = q_p_all[torch.arange(batch), p_acts]           # policy Q

        # ── IQ Bellman residuals ──────────────────────────────────────
        br_e = (q_e
                - gamma * v_e_next * (1.0 - e_dones.squeeze(-1))
                - v_e_curr)

        br_p = (q_p
                - gamma * v_p_next * (1.0 - p_dones.squeeze(-1)))

        expert_loss = -br_e.mean()
        chi2_loss   =  0.5 * (br_p ** 2).mean()
        l2_loss     =  iq_reg * (q_e ** 2).mean()

        loss = expert_loss + chi2_loss + l2_loss
        total_loss = total_loss + loss

        if qi == 0:
            info = {
                "iq_loss":   loss.item(),
                "expert_Q":  q_e.mean().item(),
                "policy_Q":  q_p.mean().item(),
                "expert_br": br_e.mean().item(),
            }

    return total_loss, info


# ──────────────────────────────────────────────────────────────────────────────
# Alpha update
# ──────────────────────────────────────────────────────────────────────────────

def compute_alpha_loss(log_alpha, q1, q2, obs, alpha, target_entropy):
    with torch.no_grad():
        q_vals  = min_q(q1(obs), q2(obs))
        probs   = policy_probs(q_vals, alpha)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
    loss = -log_alpha * (entropy - target_entropy)
    return loss, entropy.item()


# ──────────────────────────────────────────────────────────────────────────────
# Soft target update
# ──────────────────────────────────────────────────────────────────────────────

def soft_update(src: nn.Module, tgt: nn.Module, tau: float):
    for sp, tp in zip(src.parameters(), tgt.parameters()):
        tp.data.copy_(tau * sp.data + (1.0 - tau) * tp.data)


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint helper
# ──────────────────────────────────────────────────────────────────────────────

def make_checkpoint(q1, q2, obs_dim, hidden, cfg, seed=None, eval_stats=None):
    return {
        "q1":          q1.state_dict(),
        "q2":          q2.state_dict(),
        "obs_dim":     obs_dim,
        "obs_version": cfg["obs_version"],
        "n_actions":   N_ACTIONS,
        "action_set":  ACTION_SET,
        "hidden":      hidden,
        "cfg":         cfg,
        "seed":        seed,
        "eval_stats":  eval_stats,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation on fixed validation seeds
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_policy(env, q1, q2, n_episodes: int, seed_base: int) -> dict:
    """
    Greedy policy on validation seeds seed_base+1 .. seed_base+n_episodes.

    StrikerRLEnv draws defender spawns from NumPy's global RNG, so each
    episode seeds it (like play_IQ does). The training RNG state is saved
    first and restored afterwards so evaluation leaves training unchanged.
    """
    rng_state = np.random.get_state()
    goals = fails = timeouts = 0
    total_reward = 0.0

    for i in range(1, n_episodes + 1):
        np.random.seed(seed_base + i)
        obs, _ = env.reset(seed=seed_base + i)
        while True:
            with torch.no_grad():
                obs_t   = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                act_idx = min_q(q1(obs_t), q2(obs_t)).argmax(dim=-1).item()
            obs, r, term, trunc, info = env.step(index_to_action(act_idx))
            total_reward += r
            if term or trunc:
                if info.get("is_success", False):
                    goals += 1
                elif term:
                    fails += 1
                else:
                    timeouts += 1
                break

    np.random.set_state(rng_state)
    return {
        "goals":      goals,
        "fails":      fails,
        "timeouts":   timeouts,
        "episodes":   n_episodes,
        "goal_rate":  goals / n_episodes,
        "avg_reward": total_reward / n_episodes,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def train_iq():
    print("=" * 60)
    print("Discrete IQ-Learn (PURE)  –  Soccer Striker  (CPU)")
    print(f"Action space : {N_ACTIONS} discrete actions")
    print("=" * 60)

    device = torch.device("cpu")

    # ── seeding ──────────────────────────────────────────────────────
    seed = resolve_seed()
    set_seed(seed)
    save_path      = CFG["save_path"].format(seed=seed)
    save_path_best = CFG["save_path_best"].format(seed=seed)
    print(f"[Seed] {seed}   → {save_path_best}")

    # ── environment ──────────────────────────────────────────────────
    from my_envs.striker_env import StrikerRLEnv
    env     = StrikerRLEnv(obs_version=CFG["obs_version"])
    obs_dim = env.observation_space.shape[0]
    print(f"[Env]  obs_version={CFG['obs_version']}  obs_dim={obs_dim}  "
          f"n_actions={N_ACTIONS}")

    # ── double Q-networks ─────────────────────────────────────────────
    hidden = CFG["hidden"]
    q1     = DiscreteQNetwork(obs_dim, N_ACTIONS, hidden)
    q2     = DiscreteQNetwork(obs_dim, N_ACTIONS, hidden)
    q1_tgt = deepcopy(q1); q1_tgt.eval()
    q2_tgt = deepcopy(q2); q2_tgt.eval()

    q_opt = torch.optim.Adam(
        list(q1.parameters()) + list(q2.parameters()),
        lr=CFG["lr_q"]
    )

    # ── auto-tune α ──────────────────────────────────────────────────
    if CFG["learn_alpha"]:
        log_alpha = torch.tensor(np.log(CFG["alpha"]), requires_grad=True)
        alpha_opt = torch.optim.Adam([log_alpha], lr=1e-4)
        get_alpha = lambda: log_alpha.exp().item()
    else:
        log_alpha = None
        get_alpha = lambda: CFG["alpha"]

    # ── expert data ──────────────────────────────────────────────────
    e_obs, e_acts, e_nobs, e_dones = load_expert(CFG["expert_path"], device)
    if e_obs.shape[1] != obs_dim:
        raise ValueError(
            f"Expert obs dim {e_obs.shape[1]} != env obs dim {obs_dim}. "
            f"Set CFG['obs_version'] to match how the data was recorded."
        )

    # ── replay buffer ────────────────────────────────────────────────
    buf = ReplayBuffer(CFG["buffer_size"], obs_dim)

    # ── logging ──────────────────────────────────────────────────────
    log_keys = ("iq_loss", "expert_Q", "policy_Q", "expert_br", "entropy")
    logs     = {k: deque(maxlen=CFG["log_window"]) for k in log_keys}
    best_br          = -float("inf")
    best_goals       = -1
    best_reward      = -float("inf")
    best_stats       = None

    total   = CFG["total_timesteps"]
    bs      = CFG["batch_size"]
    warmup  = CFG["warmup_steps"]
    gamma   = CFG["gamma"]

    obs, _  = env.reset()
    t_start = time.time()

    for t in range(1, total + 1):

        # ── 1. collect one step ───────────────────────────────────────
        alpha = get_alpha()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            if t < warmup:
                act_idx = np.random.randint(N_ACTIONS)
            else:
                q_vals  = min_q(q1(obs_t), q2(obs_t))
                probs   = policy_probs(q_vals, alpha).squeeze(0).numpy()
                act_idx = int(np.random.choice(N_ACTIONS, p=probs))

        action   = index_to_action(act_idx)
        next_obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        buf.add(obs, act_idx, next_obs, terminated)
        obs = next_obs if not done else env.reset()[0]

        if t < warmup or buf.size < bs:
            continue

        # ── 2. update Q (pure IQ loss) ────────────────────────────────
        for _ in range(CFG["q_updates_per_step"]):
            p_o, p_a, p_n, p_d = buf.sample(bs, device)
            e_o, e_a, e_n, e_d = sample_expert(e_obs, e_acts, e_nobs, e_dones, bs)

            q_l, q_info = compute_iq_loss(
                q1, q2, q1_tgt, q2_tgt,
                e_o, e_a, e_n, e_d,
                p_o, p_a, p_n, p_d,
                alpha, gamma, CFG["iq_reg"],
            )
            q_opt.zero_grad()
            q_l.backward()
            nn.utils.clip_grad_norm_(
                list(q1.parameters()) + list(q2.parameters()), 10.0
            )
            q_opt.step()
            for k, v in q_info.items():
                if k in logs: logs[k].append(v)

        # ── 3. update α ───────────────────────────────────────────────
        if CFG["learn_alpha"] and log_alpha is not None:
            p_o, *_ = buf.sample(bs, device)
            a_loss, ent = compute_alpha_loss(
                log_alpha, q1, q2, p_o, alpha, CFG["target_entropy"]
            )
            alpha_opt.zero_grad()
            a_loss.backward()
            alpha_opt.step()
            logs["entropy"].append(ent)

        # ── 4. soft-update target networks ────────────────────────────
        soft_update(q1, q1_tgt, CFG["tau"])
        soft_update(q2, q2_tgt, CFG["tau"])

        # ── 5. eval & logging ─────────────────────────────────────────
        if t % CFG["eval_interval"] == 0:

            means      = {k: np.mean(v) for k, v in logs.items() if v}
            current_br = means.get("expert_br", 0)
            if current_br > best_br:
                best_br = current_br

            stats = evaluate_policy(
                env, q1, q2, CFG["eval_episodes"], CFG["eval_seed_base"]
            )
            # Evaluation reset the env: start a fresh training episode so the
            # next stored transition doesn't pair a stale obs with a new state.
            obs, _ = env.reset()

            print(
                f"[{t:>7,}/{total:,}]  "
                f"fps={t/(time.time()-t_start):.0f}  "
                f"IQ={means.get('iq_loss',  0):+.1f}  "
                f"Q_exp={means.get('expert_Q', 0):+.1f}  "
                f"br={means.get('expert_br', 0):+.3f}  "
                f"| EVAL goals={stats['goals']}/{stats['episodes']} "
                f"({100*stats['goal_rate']:.0f}%)  "
                f"fail={stats['fails']}  timeout={stats['timeouts']}  "
                f"avg_R={stats['avg_reward']:.1f}  "
                f"| best_goals={max(best_goals, 0)}"
            )

            # Most goals wins; average reward only breaks ties
            if (stats["goals"] > best_goals or
                    (stats["goals"] == best_goals and stats["avg_reward"] > best_reward)):
                best_goals  = stats["goals"]
                best_reward = stats["avg_reward"]
                best_stats  = dict(stats, step=t)
                torch.save(
                    make_checkpoint(q1, q2, obs_dim, hidden, CFG, seed, best_stats),
                    save_path_best
                )
                print(f"   >>> NEW BEST: {best_goals}/{stats['episodes']} goals "
                      f"(avg_R={best_reward:.1f}) saved → {save_path_best} <<<")

    # ── final save ────────────────────────────────────────────────────
    torch.save(
        make_checkpoint(q1, q2, obs_dim, hidden, CFG, seed),
        save_path
    )
    print(f"\n--- SAVED last  → {save_path} ---")
    print(f"--- SAVED best  → {save_path_best}  seed={seed}  "
          f"best={best_stats} ---")
    print("Use the _best checkpoint for play_model.py")
    env.close()


if __name__ == "__main__":
    train_iq()