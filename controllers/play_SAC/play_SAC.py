"""
Watch / evaluate a trained SAC striker
=======================================

Loads a SAC checkpoint saved by controllers/SAC/SAC.py and lets it play
with the deterministic policy (no exploration noise).

Usage
------
  1. In Webots, set the Striker robot's controller to "play_SAC".
  2. Run the simulation in real time (not fast mode) to watch it.

The observation version (15 vs 19 features) is detected from the
checkpoint, so the same script works for sac_v1_* and sac_v2_* models.

Config
-------
  CKPT_PATH      — checkpoint to play
  N_EPISODES     — episodes to play; 0 = keep playing forever
  USE_TEST_SEEDS — True: replay the test spawns (seeds 1001, 1002, ...)
                   that SAC.py and play_IQ report on, so you can watch
                   exactly the episodes behind the 97% result.
                   False: fresh random spawns every episode.
"""

from __future__ import annotations

import numpy as np
from stable_baselines3 import SAC

from my_envs.striker_env import StrikerRLEnv, OBS_DIMS

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

CKPT_PATH      = "../SAC/sac_ball_v2_r1_s1_best.zip"
N_EPISODES     = 100
USE_TEST_SEEDS = True
TEST_SEED_BASE = 1000


def main():
    model   = SAC.load(CKPT_PATH, device="cpu")
    obs_dim = model.observation_space.shape[0]
    obs_version = next(v for v, d in OBS_DIMS.items() if d == obs_dim)

    env = StrikerRLEnv(discrete=False, obs_version=obs_version)

    print("=" * 60)
    print(f"play_SAC  -  {CKPT_PATH}")
    print(f"obs_version={obs_version} ({obs_dim} features)  "
          f"episodes={'forever' if N_EPISODES == 0 else N_EPISODES}  "
          f"seeds={'test 1001+' if USE_TEST_SEEDS else 'random'}")
    print("=" * 60)

    def label(text: str):
        env.robot.setLabel(0, text, 0.01, 0.01, 0.08, 0xFFFFFF, 0.0, "Arial")

    counts = {"GOAL": 0, "FAIL": 0, "TIMEOUT": 0}
    ep = 0
    while N_EPISODES == 0 or ep < N_EPISODES:
        ep += 1
        if USE_TEST_SEEDS:
            np.random.seed(TEST_SEED_BASE + ep)       # defender spawns use NumPy's global RNG
            obs, _ = env.reset(seed=TEST_SEED_BASE + ep)
        else:
            obs, _ = env.reset()

        played = ep - 1
        rate   = f"{100 * counts['GOAL'] / played:.0f}%" if played else "-"
        label(f"ep {ep}   goals {counts['GOAL']}/{played} ({rate})")

        ep_reward, steps = 0.0, 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps     += 1
            if terminated or truncated:
                break

        outcome = ("GOAL" if info.get("is_success", False)
                   else "TIMEOUT" if truncated else "FAIL")
        counts[outcome] += 1
        print(f"  ep {ep:>3}  [{outcome:<7}]  steps={steps:>3}  "
              f"reward={ep_reward:>7.1f}  beaten={len(env.beaten_defenders)}")

    n = ep
    print()
    print("=" * 60)
    print(f"  Success : {100*counts['GOAL']/n:5.1f}%  ({counts['GOAL']}/{n})")
    print(f"  Fail    : {100*counts['FAIL']/n:5.1f}%  ({counts['FAIL']}/{n})")
    print(f"  Timeout : {100*counts['TIMEOUT']/n:5.1f}%  ({counts['TIMEOUT']}/{n})")
    print("=" * 60)
    label(f"done: {counts['GOAL']}/{n} goals")

    # Keep the simulation alive (paused robot) so the final label stays visible
    env.left_motor.setVelocity(0.0)
    env.right_motor.setVelocity(0.0)
    while env.robot.step(env.timestep) != -1:
        pass


if __name__ == "__main__":
    main()
