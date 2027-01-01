"""
SAC (from scratch, no imitation) for the soccer striker robot
==============================================================

Pure RL baseline: Stable-Baselines3 SAC on the continuous [gas, steer]
action space, using the environment reward only.

Why SAC: Webots runs a single, slow environment. SAC is off-policy and
reuses every transition from a replay buffer many times, so it needs far
fewer environment steps than on-policy PPO.

Seeding
--------
  CFG["seed"] seeds Python, NumPy (also drives defender spawns) and torch.
  Override it per run with the robot's controllerArgs, e.g. ["3"].

Checkpoint selection
---------------------
  Every eval_interval steps the deterministic policy plays eval_episodes
  episodes on FIXED validation seeds (5001, 5002, ...). The checkpoint with
  the most goals is saved (average reward breaks ties). The training RNG is
  saved/restored around evaluation so it doesn't change the training run.

Final test
-----------
  At the end, the best checkpoint is tested on the same 100 seeds as
  play_IQ (1001-1100) and success / fail / timeout rates are printed.

Comparing observation spaces
-----------------------------
  Run once with obs_version 1 (15 features) and once with 2 (19 features).
  Set it in CFG, or per Webots instance with environment variables
  (these override CFG and controllerArgs):
      SAC_OBS_VERSION=2   SAC_SEED=0
  Output files are tagged with the version and seed:
      sac_v1_s0_best.zip, sac_v2_s0_best.zip, ...
  Each run's test result is appended to sac_results.csv.
  obs_version 3 (24 features) adds the ball; it needs football_ball.wbt.
  Runs in a world with a ball are named sac_ball_* (sac_ball_results.csv).

Reward version
---------------
  reward_version 1 = original reward, 2 = goal bonus + timeout penalty +
  smaller defender bonus (see striker_env.py "Reward v2"). Set it in CFG
  or with the SAC_REWARD_VERSION env var. Files are tagged with it:
      sac_v1_r2_s1_best.zip  (obs v1, reward v2, seed 1)
  Everything printed is also written to <tag>.log next to the model.

CPU threads
------------
  PyTorch uses every core by default; with small networks and several
  Webots instances running, that makes the processes fight each other.
  SAC_THREADS (env var, default 2) caps the PyTorch threads per run.

Dependencies
------------
    pip install stable-baselines3 torch numpy gymnasium
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from collections import deque

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from my_envs.striker_env import StrikerRLEnv

# Cap PyTorch CPU threads per run (see "CPU threads" above)
N_THREADS = int(os.environ.get("SAC_THREADS") or 2)
torch.set_num_threads(N_THREADS)

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

CFG = dict(
    obs_version      = 1,           # 1 = 15 features, 2 = 19 features, 3 = 24 (with ball)
    reward_version   = 2,           # 1 = original reward, 2 = see striker_env "Reward v2"
    seed             = 0,           # overridden by controller arg 1
    total_timesteps  = 300_000,

    # SAC
    learning_rate    = 3e-4,
    buffer_size      = 300_000,
    learning_starts  = 5_000,       # random actions first, to fill the buffer
    batch_size       = 256,
    gamma            = 0.99,
    tau              = 0.005,
    train_freq       = 1,
    gradient_steps   = 1,
    ent_coef         = "auto",
    hidden           = [256, 256],

    # evaluation / checkpointing
    eval_interval    = 25_000,
    eval_episodes    = 30,
    eval_seed_base   = 5000,        # validation seeds 5001..5030
    test_episodes    = 100,
    test_seed_base   = 1000,        # test seeds 1001..1100 (same as play_IQ)
    log_window       = 50,          # training episodes in the rolling goal rate
)


def resolve_seed() -> int:
    """Priority: SAC_SEED env var > controller arg 1 > CFG['seed']."""
    if os.environ.get("SAC_SEED"):
        return int(os.environ["SAC_SEED"])
    if len(sys.argv) > 1:
        try:
            return int(sys.argv[1])
        except ValueError:
            warnings.warn(f"Ignoring non-integer controller arg {sys.argv[1]!r}")
    return CFG["seed"]


def resolve_obs_version() -> int:
    """Priority: SAC_OBS_VERSION env var > CFG['obs_version']."""
    if os.environ.get("SAC_OBS_VERSION"):
        return int(os.environ["SAC_OBS_VERSION"])
    return CFG["obs_version"]


def resolve_reward_version() -> int:
    """Priority: SAC_REWARD_VERSION env var > CFG['reward_version']."""
    if os.environ.get("SAC_REWARD_VERSION"):
        return int(os.environ["SAC_REWARD_VERSION"])
    return CFG["reward_version"]


class _Tee:
    """Write everything printed to both the console and a log file."""
    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", buffering=1)
    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
    def flush(self):
        self.stream.flush()
        self.file.flush()


def append_result(row: str, path: str):
    """Append one CSV row to the results file (handy when runs are headless)."""
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write("obs_version,reward_version,seed,success_pct,fail_pct,timeout_pct,avg_reward,best_step\n")
        f.write(row + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation on fixed seeds
# ──────────────────────────────────────────────────────────────────────────────

def run_episodes(env: StrikerRLEnv, model, n: int, seed_base: int) -> dict:
    """Deterministic policy on seeds seed_base+1 .. seed_base+n."""
    rng_state = np.random.get_state()
    goals = fails = timeouts = 0
    total_reward = 0.0
    for i in range(1, n + 1):
        np.random.seed(seed_base + i)            # defender spawns use NumPy's global RNG
        obs, _ = env.reset(seed=seed_base + i)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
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
    return dict(goals=goals, fails=fails, timeouts=timeouts, episodes=n,
                goal_rate=goals / n, avg_reward=total_reward / n)


class GoalRateCallback(BaseCallback):
    """Periodic fixed-seed evaluation; saves the checkpoint with the most goals."""

    def __init__(self, raw_env: StrikerRLEnv, save_path_best: str):
        super().__init__()
        self.raw_env        = raw_env
        self.save_path_best = save_path_best
        self.last_eval      = 0
        self.best_goals     = -1
        self.best_reward    = -float("inf")
        self.best_stats     = None
        self.train_success  = deque(maxlen=CFG["log_window"])
        self.n_episodes     = 0
        self.t_start        = time.time()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:                 # Monitor marks episode end
                self.n_episodes += 1
                self.train_success.append(float(info.get("is_success", False)))
        return True

    def _on_rollout_end(self) -> None:
        # Evaluate here (not in _on_step): SB3 has already stored the last
        # transition, so we can safely reset the env afterwards.
        if self.num_timesteps - self.last_eval < CFG["eval_interval"]:
            return
        self.last_eval = self.num_timesteps

        stats = run_episodes(self.raw_env, self.model,
                             CFG["eval_episodes"], CFG["eval_seed_base"])
        # Evaluation moved the env: start a fresh training episode
        self.model._last_obs = self.training_env.reset()

        train_rate = np.mean(self.train_success) if self.train_success else 0.0
        print(
            f"[{self.num_timesteps:>7,}/{CFG['total_timesteps']:,}]  "
            f"fps={self.num_timesteps / (time.time() - self.t_start):.0f}  "
            f"train_eps={self.n_episodes}  "
            f"train_goal_rate(last {len(self.train_success)})={100*train_rate:.0f}%  "
            f"| EVAL goals={stats['goals']}/{stats['episodes']} "
            f"({100*stats['goal_rate']:.0f}%)  fail={stats['fails']}  "
            f"timeout={stats['timeouts']}  avg_R={stats['avg_reward']:.1f}"
        )

        if (stats["goals"] > self.best_goals or
                (stats["goals"] == self.best_goals and stats["avg_reward"] > self.best_reward)):
            self.best_goals  = stats["goals"]
            self.best_reward = stats["avg_reward"]
            self.best_stats  = dict(stats, step=self.num_timesteps)
            self.model.save(self.save_path_best)
            print(f"   >>> NEW BEST: {self.best_goals}/{stats['episodes']} goals "
                  f"-> {self.save_path_best} <<<")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def train_sac():
    seed = resolve_seed()
    obs_version = resolve_obs_version()
    reward_version = resolve_reward_version()
    CFG["obs_version"] = obs_version      # so the saved config/logs match this run
    CFG["reward_version"] = reward_version

    env = StrikerRLEnv(discrete=False, obs_version=obs_version,
                       reward_version=reward_version)

    # Ball runs get their own names so they never overwrite ball-less models
    prefix = "sac_ball" if env.has_ball else "sac"
    results_path = f"{prefix}_results.csv"
    tag  = f"{prefix}_v{obs_version}_r{reward_version}_s{seed}"
    sys.stdout = _Tee(sys.stdout, f"{tag}.log")
    save_path, save_path_best = f"{tag}.zip", f"{tag}_best.zip"

    print("=" * 60)
    print(f"SAC from scratch  -  obs_version={obs_version}  reward_version={reward_version}  "
          f"ball={env.has_ball}  seed={seed}  torch_threads={torch.get_num_threads()}")
    print("=" * 60)

    model = SAC(
        policy          = "MlpPolicy",
        env             = env,                  # SB3 wraps it in Monitor + DummyVecEnv
        learning_rate   = CFG["learning_rate"],
        buffer_size     = CFG["buffer_size"],
        learning_starts = CFG["learning_starts"],
        batch_size      = CFG["batch_size"],
        gamma           = CFG["gamma"],
        tau             = CFG["tau"],
        train_freq      = CFG["train_freq"],
        gradient_steps  = CFG["gradient_steps"],
        ent_coef        = CFG["ent_coef"],
        policy_kwargs   = dict(net_arch=CFG["hidden"], activation_fn=torch.nn.ReLU),
        seed            = seed,                 # seeds python / numpy / torch
        device          = "cpu",
        verbose         = 0,
    )

    callback = GoalRateCallback(env, save_path_best)
    model.learn(total_timesteps=CFG["total_timesteps"], callback=callback)
    model.save(save_path)
    print(f"\n--- SAVED last -> {save_path}")
    print(f"--- SAVED best -> {save_path_best}  {callback.best_stats}")

    # ── final test of the best checkpoint on play_IQ's 100 seeds ─────
    best = SAC.load(save_path_best, device="cpu") if callback.best_stats else model
    stats = run_episodes(env, best, CFG["test_episodes"], CFG["test_seed_base"])
    n = stats["episodes"]
    print()
    print("=" * 60)
    print(f"SAC TEST  -  obs_v{obs_version}  reward_v{reward_version}  seed={seed}  ({n} episodes)")
    print("=" * 60)
    print(f"  Success rate : {100*stats['goals']/n:5.1f}%  ({stats['goals']}/{n})")
    print(f"  Failure rate : {100*stats['fails']/n:5.1f}%  ({stats['fails']}/{n})")
    print(f"  Timeout rate : {100*stats['timeouts']/n:5.1f}%  ({stats['timeouts']}/{n})")
    print(f"  Avg reward   : {stats['avg_reward']:.2f}")
    row = (f"{obs_version},{reward_version},{seed},{100*stats['goals']/n:.1f},"
           f"{100*stats['fails']/n:.1f},{100*stats['timeouts']/n:.1f},"
           f"{stats['avg_reward']:.2f},"
           f"{callback.best_stats['step'] if callback.best_stats else ''}")
    append_result(row, results_path)
    print(f"CSV (appended to {results_path}): {row}")


if __name__ == "__main__":
    train_sac()
