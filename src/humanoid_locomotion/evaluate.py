"""Evaluation: push-survival sweep for a controller, and walking stats for a PPO policy.

Push protocol: robot stands (or walks) for 1 s, then receives one instantaneous horizontal
velocity change of magnitude dv in a uniformly random direction; survival = no fall within the
next 4 s.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def push_survival(
    ctrl: Controller,
    dvs: list[float],
    trials: int = 20,
    command: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seed: int = 0,
) -> dict[float, float]:
    env = G1WalkEnv(EnvConfig(fixed_command=command, pushes=False))
    rng = np.random.default_rng(seed)
    out: dict[float, float] = {}
    pre, post = int(1.0 / CTRL_DT), int(4.0 / CTRL_DT)
    for dv in dvs:
        alive = 0
        for t in range(trials):
            obs, _ = env.reset(seed=seed * 1000 + t)
            fell = False
            for i in range(pre + post):
                if i == pre:
                    ang = rng.uniform(0, 2 * np.pi)
                    env.apply_push(dv * np.array([np.cos(ang), np.sin(ang)]))
                obs, _, term, _, _ = env.step(ctrl.act(obs))
                if term:
                    fell = True
                    break
            alive += int(not fell)
        out[dv] = alive / trials
    return out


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
    ap.add_argument("--walk", action="store_true", help="also report walking episode stats")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()
    ctrl = make_controller(args.controller)
    dvs = [float(x) for x in args.dvs.split(",")]
    res: dict[str, object] = {"controller": args.controller}
    surv = push_survival(ctrl, dvs, args.trials)
    res["push_survival"] = {f"{k:.2f}": v for k, v in surv.items()}
    for k, v in surv.items():
        print(f"push {k:.2f} m/s: survival {v:.0%} ({args.trials} trials)")
    if args.walk:
        res["walk"] = walk_stats(ctrl)
        print(res["walk"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
