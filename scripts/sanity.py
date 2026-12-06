"""Quick walking check of the newest checkpoint in a run dir: forward speed at fixed commands.

.venv/bin/python scripts/sanity.py runs/ppo_walk2 [--vx 0.2,0.4,0.6] [--seconds 10]
"""

from __future__ import annotations

import argparse

import numpy as np

from humanoid_locomotion.env import EnvConfig, G1WalkEnv
from humanoid_locomotion.policy import PPOPolicy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--vx", default="0.0,0.2,0.4,0.6")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--episodes", type=int, default=2)
    args = ap.parse_args()
    pol = PPOPolicy(args.run)
    print(f"checkpoint: {pol.zip_path.name}")
    for vx in (float(v) for v in args.vx.split(",")):
        env = G1WalkEnv(EnvConfig(fixed_command=(vx, 0.0, 0.0), max_steps=10**9))
        lens, speeds = [], []
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=100 + ep)
            n = int(args.seconds / 0.02)
            x0, i = float(env.data.qpos[0]), 0
            for i in range(1, n + 1):  # noqa: B007
                obs, _, term, _, _ = env.step(pol.act(obs))
                if term:
                    break
            lens.append(i * 0.02)
            speeds.append((float(env.data.qpos[0]) - x0) / (i * 0.02))
        print(
            f"vx_cmd {vx:+.2f}: survived {np.mean(lens):5.1f}/{args.seconds:.0f} s, "
            f"mean forward speed {np.mean(speeds):+.3f} m/s"
        )


if __name__ == "__main__":
    main()
