"""Evaluation: push-survival sweep for a controller, and walking stats for a PPO policy.

Push protocol: robot stands (or walks) for 1 s, then receives one instantaneous horizontal
velocity change of magnitude dv in a uniformly random direction; survival = no fall within the
next 4 s. Trial t uses env seed ``seed * 1000 + t`` and its own push-direction generator seeded
with the same number, so every controller and every push size sees the same randomized robots,
gait phases and push directions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from humanoid_locomotion.baseline import AnkleHipBalance, Controller, PDStand
from humanoid_locomotion.env import CTRL_DT, EnvConfig, G1WalkEnv
from humanoid_locomotion.policy import PPOPolicy


def make_controller(name: str) -> Controller:
    if name == "pd_stand":
        return PDStand()
    if name == "ankle_hip":
        return AnkleHipBalance()
    return PPOPolicy(name)


PRE_PUSH_S = 1.0
# conditions of the push sweep: standing still, and walking forward at 0.4 m/s
CONDITIONS: dict[str, tuple[float, float, float]] = {
    "stand": (0.0, 0.0, 0.0),
    "walk": (0.4, 0.0, 0.0),
}
POST_PUSH_S = 4.0


def push_direction(trial_seed: int) -> float:
    return float(np.random.default_rng(trial_seed).uniform(0, 2 * np.pi))


def push_trial(ctrl: Controller, env: G1WalkEnv, dv: float, trial_seed: int) -> tuple[bool, float]:
    """One push trial. Returns (survived, distance walked along x in the trial)."""
    obs, _ = env.reset(seed=trial_seed)
    x0 = float(env.data.qpos[0])
    pre, post = int(PRE_PUSH_S / CTRL_DT), int(POST_PUSH_S / CTRL_DT)
    ang = push_direction(trial_seed)
    for i in range(pre + post):
        if i == pre:
            env.apply_push(dv * np.array([np.cos(ang), np.sin(ang)]))
        obs, _, term, _, _ = env.step(ctrl.act(obs))
        if term:
            return False, float(env.data.qpos[0]) - x0
    return True, float(env.data.qpos[0]) - x0


def push_survival_trials(
    ctrl: Controller,
    dvs: list[float],
    trials: int = 20,
    command: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seed: int = 0,
) -> dict[float, list[bool]]:
    """Per-trial survival for each push size (same trial seeds for every dv)."""
    env = G1WalkEnv(EnvConfig(fixed_command=command, pushes=False))
    return {
        dv: [push_trial(ctrl, env, dv, seed * 1000 + t)[0] for t in range(trials)] for dv in dvs
    }


def push_survival(
    ctrl: Controller,
    dvs: list[float],
    trials: int = 20,
    command: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seed: int = 0,
) -> dict[float, float]:
    res = push_survival_trials(ctrl, dvs, trials, command, seed)
    return {dv: float(np.mean(v)) for dv, v in res.items()}


def pick_gif_episode(
    sweep: dict[str, Any], before: str, after: str, cond: str
) -> tuple[float, int]:
    """Deterministic choice of the before/after GIF episode from a push sweep: the push size
    with the largest survival gap after - before (ties: the smaller push), then the lowest trial
    index in which ``before`` fell and ``after`` survived."""
    b = sweep["cells"][before][cond]["survived"]
    a = sweep["cells"][after][cond]["survived"]
    dvs = sorted(b, key=float)
    gaps = [float(np.mean(a[d]) - np.mean(b[d])) for d in dvs]
    best = dvs[int(np.argmax(gaps))]  # argmax returns the first maximum, i.e. the smaller push
    for t, (sb, sa) in enumerate(zip(b[best], a[best], strict=True)):
        if not sb and sa:
            return float(best), t
    raise ValueError("no trial in which before fell and after survived")


def walk_stats(ctrl: Controller, episodes: int = 5, seed: int = 0) -> dict[str, float]:
    env = G1WalkEnv(EnvConfig(pushes=False))
    lens, vel_err = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        n = 0
        for n in range(1, env.cfg.max_steps + 1):  # noqa: B007
            obs, _, term, trunc, info = env.step(ctrl.act(obs))
            vel_err.append(abs(float(env.data.qvel[0]) - env.command[0]))
            if term or trunc:
                break
        lens.append(n)
    return {
        "mean_episode_len": float(np.mean(lens)),
        "max_episode_len": float(env.cfg.max_steps),
        "mean_abs_vx_error": float(np.mean(vel_err)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="ankle_hip", help="pd_stand | ankle_hip | run dir")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--dvs", default="0.0,0.2,0.4,0.6,0.8")
    ap.add_argument("--command", default="0,0,0", help="vx,vy,wz during the push trials")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--walk", action="store_true", help="also report walking episode stats")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()
    ctrl = make_controller(args.controller)
    dvs = [float(x) for x in args.dvs.split(",")]
    cx, cy, cz = (float(x) for x in args.command.split(","))
    res: dict[str, object] = {
        "controller": args.controller,
        "command": [cx, cy, cz],
        "trials": args.trials,
        "seed": args.seed,
    }
    per_trial = push_survival_trials(ctrl, dvs, args.trials, (cx, cy, cz), args.seed)
    res["push_survival"] = {f"{k:.2f}": float(np.mean(v)) for k, v in per_trial.items()}
    res["survived"] = {f"{k:.2f}": [int(b) for b in v] for k, v in per_trial.items()}
    for k, v in per_trial.items():
        print(f"push {k:.2f} m/s: survival {np.mean(v):.0%} ({args.trials} trials)")
    if args.walk:
        res["walk"] = walk_stats(ctrl)
        print(res["walk"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
