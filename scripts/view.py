"""Live MuJoCo viewer for the G1: PD stance, ankle/hip balance baseline, or a PPO policy.

macOS:  .venv/bin/mjpython scripts/view.py [--controller ankle_hip|pd_stand|runs/ppo_walk]
Linux:  python scripts/view.py ...

Keys (viewer window focused):
  Up / Down     forward speed +/- 0.1 m/s      Left / Right  turn rate +/- 0.2 rad/s
  Space         stop (zero command)            P  push the robot (random direction)
  R             reset

Headless check (no window, same control loop): ``python scripts/view.py --headless 200``
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from humanoid_locomotion.baseline import Controller
from humanoid_locomotion.env import CMD_HIGH, CMD_LOW, CTRL_DT, EnvConfig, G1WalkEnv
from humanoid_locomotion.evaluate import make_controller

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE = 265, 264, 263, 262, 32


class ViewerLoop:
    """The viewer's control loop without the window: keys, pushes, resets and policy steps."""

    def __init__(self, controller: str, vx: float, push: float, auto_push: float) -> None:
        self.env = G1WalkEnv(
            EnvConfig(fixed_command=(vx, 0.0, 0.0), randomize=False, obs_noise=False)
        )
        self.ctrl: Controller = make_controller(controller)
        self.obs, _ = self.env.reset(seed=0)
        self.push, self.auto_push = push, auto_push
        self.push_pending = self.reset_pending = False
        self.rng = np.random.default_rng()
        self.since_push = 0.0
        self.falls = 0

    def on_key(self, key: int) -> None:
        cmd = self.env.command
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
            self.push_pending = True
        elif key == ord("R"):
            self.reset_pending = True
        np.clip(cmd, CMD_LOW, CMD_HIGH, out=cmd)
        print(f"command vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}")

    def step(self) -> None:
        self.since_push += CTRL_DT
        auto = self.auto_push > 0 and self.since_push > self.auto_push
        if self.push_pending or auto:
            ang = self.rng.uniform(0, 2 * np.pi)
            self.env.apply_push(self.push * np.array([np.cos(ang), np.sin(ang)]))
            self.push_pending, self.since_push = False, 0.0
        self.obs, _, term, _, _ = self.env.step(self.ctrl.act(self.obs))
        if term or self.reset_pending:
            self.falls += int(term)
            cmd = self.env.command.copy()
            self.obs, _ = self.env.reset()
            self.env.command[:] = cmd
            self.reset_pending = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="ankle_hip", help="pd_stand | ankle_hip | run dir")
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--push", type=float, default=0.4, help="push magnitude for the P key (m/s)")
    ap.add_argument("--auto-push", type=float, default=0.0, help="push every N seconds (0=off)")
    ap.add_argument("--headless", type=int, default=0, help="run N steps without a window")
    args = ap.parse_args()
    loop = ViewerLoop(args.controller, args.vx, args.push, args.auto_push)
    env = loop.env

    if args.headless:
        x0 = float(env.data.qpos[0])
        for _ in range(args.headless):
            loop.step()
        dist = float(env.data.qpos[0]) - x0
        print(f"headless: {args.headless} steps, falls {loop.falls}, moved {dist:+.2f} m along x")
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=loop.on_key) as viewer:
        viewer.cam.trackbodyid = env.model.body("pelvis").id
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance = 3.0
        while viewer.is_running():
            t0 = time.time()
            loop.step()
            viewer.sync()
            time.sleep(max(0.0, CTRL_DT - (time.time() - t0)))


if __name__ == "__main__":
    main()
