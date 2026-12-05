"""Live MuJoCo viewer for the G1: PD stance, ankle/hip balance baseline, or a PPO policy.

macOS:  .venv/bin/mjpython scripts/view.py [--controller ankle_hip|pd_stand|runs/ppo_walk]
Linux:  python scripts/view.py ...

Keys (viewer window focused):
  Up / Down     forward speed +/- 0.1 m/s      Left / Right  turn rate +/- 0.2 rad/s
  Space         stop (zero command)            P  push the robot (random direction)
  R             reset
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from humanoid_locomotion.env import CMD_HIGH, CMD_LOW, CTRL_DT, EnvConfig, G1WalkEnv
from humanoid_locomotion.evaluate import make_controller

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE = 265, 264, 263, 262, 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="ankle_hip", help="pd_stand | ankle_hip | run dir")
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--push", type=float, default=0.4, help="push magnitude for the P key (m/s)")
    ap.add_argument("--auto-push", type=float, default=0.0, help="push every N seconds (0=off)")
    args = ap.parse_args()

    env = G1WalkEnv(EnvConfig(fixed_command=(args.vx, 0.0, 0.0), randomize=False, obs_noise=False))
    ctrl = make_controller(args.controller)
    obs, _ = env.reset(seed=0)
    state = {"push": False, "reset": False}
    rng = np.random.default_rng()

    def on_key(key: int) -> None:
        cmd = env.command
        if key == KEY_UP:
            cmd[0] += 0.1
        elif key == KEY_DOWN:
            cmd[0] -= 0.1
        elif key == KEY_LEFT:
            cmd[2] += 0.2
        elif key == KEY_RIGHT:
            cmd[2] -= 0.2
        elif key == KEY_SPACE:
            cmd[:] = 0.0
        elif key == ord("P"):
            state["push"] = True
        elif key == ord("R"):
            state["reset"] = True
        np.clip(cmd, CMD_LOW, CMD_HIGH, out=cmd)
        print(f"command vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}")

    last_push = time.time()
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.trackbodyid = env.model.body("pelvis").id
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance = 3.0
        while viewer.is_running():
            t0 = time.time()
            auto = args.auto_push > 0 and t0 - last_push > args.auto_push
            if state["push"] or auto:
                ang = rng.uniform(0, 2 * np.pi)
                env.apply_push(args.push * np.array([np.cos(ang), np.sin(ang)]))
                state["push"], last_push = False, t0
            obs, _, term, _, _ = env.step(ctrl.act(obs))
            if term or state["reset"]:
                cmd = env.command.copy()
                obs, _ = env.reset()
                env.command[:] = cmd
                state["reset"] = False
            viewer.sync()
            time.sleep(max(0.0, CTRL_DT - (time.time() - t0)))


if __name__ == "__main__":
    main()
