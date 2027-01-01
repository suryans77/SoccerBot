"""
Human-gated DAgger (HG-DAgger) data collector for the striker
==============================================================

Why
----
The expert demos only contain clean, successful runs, so the learned
policy has never seen what to do after it makes a mistake (compounding
error / covariate shift). DAgger fixes this by letting the *policy* drive
and recording the *expert's* corrections in the states the policy actually
reaches.

How it works
-------------
  1. The trained IQ-Learn policy drives (greedy argmax of min(Q1, Q2)).
  2. When it is about to mess up, press SPACE to take over.
     From then on, every step is recorded with YOUR action, exactly like
     record_expert (no key pressed = [0, 0]).
  3. Press SPACE again to hand control back to the policy. That ends the
     recorded segment.
  4. Retrain pure_iq with the original demos + the DAgger files:
         CFG["expert_path"] = ["full_data_raw.pkl",
                               "../dagger/dagger_r1_raw.pkl", ...]
     then set POLICY_CKPT here to the new checkpoint, bump ROUND, repeat.
     3-4 rounds is typical.

Only human-controlled steps are recorded. If an episode ends in failure
(out of bounds) while YOU are driving, that segment is dropped, because
it is not a good demonstration. Segments that end at a goal or timeout,
or that you hand back to the policy, are kept.

Data format (compatible with pure_iq's loader)
-----------------------------------------------
  {"obs", "action", "next_obs", "terminal", "done"}
  next_obs / terminal are stored explicitly because segments are not
  contiguous episodes. "done" marks the end of each segment so tools that
  only read obs/action/done (e.g. BC) still see sensible boundaries.

Files written (per ROUND)
--------------------------
  dagger_r{ROUND}_raw.pkl       — your corrections (use this for pure_iq,
                                  same as full_data_raw.pkl today)
  dagger_r{ROUND}.pkl           — raw + left/right mirrored copy
  dagger_r{ROUND}_autosave.pkl  — written after every episode and on crash

Controls (click the 3D view first so Webots gets the key presses)
------------------------------------------------------------------
  SPACE  — toggle control: POLICY ⇄ HUMAN
  W / S  — forward / backward   (HUMAN mode)
  A / D  — turn left / right    (HUMAN mode)
  N      — end the episode now, keep its corrections
  R      — end the episode now, discard its corrections
  Q      — quit, mirror, save

Tip: slow the simulation down in Webots (run in real time, not fast mode)
so you have time to react before the policy crashes.
"""

from __future__ import annotations

import atexit
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from controller import Keyboard

from my_envs.striker_env import StrikerRLEnv, ACTION_SET, MIRROR_OBS_INDICES

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

POLICY_CKPT = "full_pureIQ_2.pt"   # IQ-Learn checkpoint (pure_iq format)
ROUND       = 1                                  # DAgger round → output file names

RAW_PATH      = f"dagger_r{ROUND}_raw.pkl"
MIRRORED_PATH = f"dagger_r{ROUND}.pkl"
AUTOSAVE_PATH = f"dagger_r{ROUND}_autosave.pkl"

KEY_SPACE = ord(' ')

# ──────────────────────────────────────────────────────────────────────────────
# Policy network — must match pure_iq.py exactly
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
    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.net = _mlp(obs_dim, n_actions, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class IQPolicy:
    """Greedy policy: argmax over min(Q1, Q2)."""

    def __init__(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.obs_dim     = ckpt["obs_dim"]
        self.obs_version = ckpt.get("obs_version", 1)
        n_actions        = ckpt["n_actions"]
        hidden           = ckpt["hidden"]

        self.q1 = DiscreteQNetwork(self.obs_dim, n_actions, hidden)
        self.q2 = DiscreteQNetwork(self.obs_dim, n_actions, hidden)
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1.eval()
        self.q2.eval()
        print(f"[Policy]  {path}  obs_version={self.obs_version}  "
              f"obs_dim={self.obs_dim}  seed={ckpt.get('seed')}  "
              f"eval={ckpt.get('eval_stats')}")

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            idx   = torch.min(self.q1(obs_t), self.q2(obs_t)).argmax(dim=-1).item()
        return ACTION_SET[idx].copy()


# ──────────────────────────────────────────────────────────────────────────────
# Persistence + mirroring
# ──────────────────────────────────────────────────────────────────────────────

def load_data(path: str) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"[Load]  {len(data)} transitions from '{path}'")
    return data


def save_data(data: list[dict], path: str, label: str = ""):
    with open(path, "wb") as f:
        pickle.dump(data, f)
    tag = f" ({label})" if label else ""
    print(f"[Save{tag}]  {len(data)} transitions → '{path}'")


def mirror_dataset(data: list[dict], obs_version: int) -> list[dict]:
    """[originals] + [left/right mirrored copies] (blocks, not interleaved)."""
    idx = MIRROR_OBS_INDICES[obs_version]
    mirrored = []
    for t in data:
        m = dict(t)
        m["obs"]      = t["obs"].copy()
        m["next_obs"] = t["next_obs"].copy()
        m["action"]   = t["action"].copy()
        m["obs"][idx]      = -m["obs"][idx]
        m["next_obs"][idx] = -m["next_obs"][idx]
        m["action"][1]     = -m["action"][1]      # negate steer
        mirrored.append(m)
    return list(data) + mirrored


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def run():
    policy   = IQPolicy(POLICY_CKPT)
    env      = StrikerRLEnv(obs_version=policy.obs_version)
    keyboard = Keyboard()
    keyboard.enable(env.timestep)

    if env.observation_space.shape[0] != policy.obs_dim:
        raise ValueError("Checkpoint obs_dim does not match the environment.")

    # ── resume ───────────────────────────────────────────────────────
    # The autosave is written after every episode, the raw file only on Q,
    # so after a crash the autosave is the more complete of the two.
    raw, auto = load_data(RAW_PATH), load_data(AUTOSAVE_PATH)
    data = auto if len(auto) > len(raw) else raw

    def emergency_save():
        if data:
            save_data(data, AUTOSAVE_PATH, label="emergency")
    atexit.register(emergency_save)

    def show_mode(human: bool):
        text  = "HUMAN (recording)" if human else "POLICY"
        color = 0xFF3030 if human else 0x30C030
        env.robot.setLabel(0, f"DAgger r{ROUND}: {text}", 0.01, 0.01, 0.1,
                           color, 0.0, "Arial")

    print()
    print("=" * 56)
    print(f"HG-DAgger round {ROUND}")
    print("  SPACE : toggle POLICY ⇄ HUMAN")
    print("  W/S/A/D : drive (HUMAN mode)")
    print("  N : end episode, keep    R : end episode, discard")
    print("  Q : quit, mirror, save")
    print("=" * 56)

    # ── session stats ─────────────────────────────────────────────────
    n_episodes     = 0
    n_unassisted   = 0      # episodes with no intervention
    n_unassist_gol = 0      # ...that the policy scored on its own
    n_interventions = 0

    prev_keys = set()

    while True:
        obs, _     = env.reset()
        human      = False
        intervened = False
        episode    = []     # finished segments' transitions for this episode
        segment    = []     # transitions of the active human segment
        show_mode(human)

        def close_segment():
            if segment:
                segment[-1]["done"] = True
                episode.extend(segment)
                segment.clear()

        while True:
            # ── read all keys pressed this step ───────────────────────
            keys = set()
            key  = keyboard.getKey()
            while key != -1:
                keys.add(key)
                key = keyboard.getKey()
            pressed = keys - prev_keys        # rising edges only
            prev_keys = keys

            if ord('Q') in pressed:
                close_segment()
                data.extend(episode)
                finish(data, policy.obs_version, n_episodes, n_unassisted,
                       n_unassist_gol, n_interventions)
                sys.exit(0)

            if ord('R') in pressed:
                print(f"--> Discarded episode ({len(episode) + len(segment)} frames)")
                break

            if ord('N') in pressed:
                close_segment()
                data.extend(episode)
                n_episodes += 1
                print(f"--> Ended early, kept {len(episode)} frames  total={len(data)}")
                save_data(data, AUTOSAVE_PATH, label="autosave")
                break

            if KEY_SPACE in pressed:
                human = not human
                if human:
                    intervened = True
                    n_interventions += 1
                else:
                    close_segment()
                print(f"[Mode]  {'HUMAN — recording' if human else 'POLICY'}")
                show_mode(human)

            # ── choose action ─────────────────────────────────────────
            if human:
                action = np.zeros(2, dtype=np.float32)
                if   ord('W') in keys: action[0] =  1.0
                elif ord('S') in keys: action[0] = -1.0
                if   ord('A') in keys: action[1] =  1.0
                elif ord('D') in keys: action[1] = -1.0
            else:
                action = policy.act(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)

            if human:
                segment.append({
                    "obs":      obs.copy(),
                    "action":   action.copy(),
                    "next_obs": next_obs.copy(),
                    "terminal": bool(terminated),
                    "done":     False,
                })

            obs = next_obs

            if terminated or truncated:
                success = info.get("is_success", False)
                if human and terminated and not success:
                    print(f"--> You crashed while driving — dropping that "
                          f"segment ({len(segment)} frames)")
                    segment.clear()
                close_segment()
                data.extend(episode)
                n_episodes += 1

                if not intervened:
                    n_unassisted += 1
                    n_unassist_gol += int(success)

                outcome = "GOAL" if success else ("TIMEOUT" if truncated else "FAIL")
                who     = "assisted" if intervened else "policy only"
                print(f"--> [{outcome}] ({who})  kept {len(episode)} frames  "
                      f"total={len(data)}  "
                      f"policy-only goals {n_unassist_gol}/{n_unassisted}")
                save_data(data, AUTOSAVE_PATH, label="autosave")
                break


def finish(data, obs_version, n_episodes, n_unassisted, n_unassist_gol,
           n_interventions):
    print()
    print("=" * 56)
    print(f"Episodes: {n_episodes}   interventions: {n_interventions}")
    if n_unassisted:
        print(f"Policy-only episodes: {n_unassisted}  "
              f"goals: {n_unassist_gol} "
              f"({100 * n_unassist_gol / n_unassisted:.0f}%)")
    n_segments = sum(1 for t in data if t["done"])
    print(f"Recorded: {len(data)} transitions in {n_segments} segments")
    print("=" * 56)
    if data:
        save_data(data, RAW_PATH, label="raw")
        save_data(mirror_dataset(data, obs_version), MIRRORED_PATH,
                  label="raw+mirrored")
        print(f"Add '{RAW_PATH}' to pure_iq CFG['expert_path'] and retrain.")


if __name__ == "__main__":
    run()
