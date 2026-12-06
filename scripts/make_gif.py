"""Side-by-side GIF of the same push trial for two controllers (offscreen mujoco.Renderer).

    .venv/bin/python scripts/make_gif.py --sweep results/push_sweep.json \
        --before models/ppo_walk --after models/ppo_push --out media/push_walk.gif

Episode selection rule (deterministic, documented in the README): in the sweep's walking
condition, take the push size with the largest survival gap after - before (ties: smaller push);
within it, the lowest trial index where ``before`` fell and ``after`` survived. The trial is then
replayed with exactly the seed and push direction used in the sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from humanoid_locomotion.env import CTRL_DT, EnvConfig, G1WalkEnv
from humanoid_locomotion.evaluate import (
    CONDITIONS,
    POST_PUSH_S,
    PRE_PUSH_S,
    make_controller,
    pick_gif_episode,
    push_direction,
)

W, H = 360, 300
STRIDE = 3  # render every 3rd control step (60 ms), played back in real time


def rollout_frames(
    name: str, command: tuple[float, float, float], dv: float, trial_seed: int, label: str
) -> list[Image.Image]:
    ctrl = make_controller(name)
    env = G1WalkEnv(EnvConfig(fixed_command=command, pushes=False))
    obs, _ = env.reset(seed=trial_seed)
    renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.model.body("pelvis").id
    cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 130.0
    pre, post = int(PRE_PUSH_S / CTRL_DT), int(POST_PUSH_S / CTRL_DT)
    ang = push_direction(trial_seed)
    frames: list[Image.Image] = []
    status, fell_at = "", None
    for i in range(pre + post):
        if i == pre:
            env.apply_push(dv * np.array([np.cos(ang), np.sin(ang)]))
        obs, _, term, _, _ = env.step(ctrl.act(obs))
        if term and fell_at is None:
            fell_at = i
        if fell_at is not None and i - fell_at > 10:
            status = "FELL"
            break
        if i % STRIDE == 0:
            renderer.update_scene(env.data, cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            draw.text((8, 6), label, fill=(255, 255, 255))
            draw.text((8, 20), f"t = {(i + 1) * CTRL_DT:4.2f} s", fill=(255, 255, 255))
            if pre <= i < pre + 25:
                draw.text((8, 34), f"PUSH {dv:.1f} m/s", fill=(255, 80, 80))
            frames.append(img)
    if status == "FELL":
        last = frames[-1].copy()
        ImageDraw.Draw(last).text((W // 2 - 14, H // 2), "FELL", fill=(255, 60, 60))
        frames.append(last)
    else:
        last = frames[-1].copy()
        ImageDraw.Draw(last).text((W // 2 - 30, 34), "RECOVERED", fill=(90, 255, 90))
        frames.append(last)
    renderer.close()
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/push_sweep.json")
    ap.add_argument("--before", default="models/ppo_walk")
    ap.add_argument("--after", default="models/ppo_push")
    ap.add_argument("--condition", default="walk", choices=list(CONDITIONS))
    ap.add_argument("--out", default="media/push_walk.gif")
    args = ap.parse_args()
    sweep = json.loads(Path(args.sweep).read_text())
    dv, trial = pick_gif_episode(sweep, args.before, args.after, args.condition)
    seed = sweep["seed"] * 1000 + trial
    print(f"selected: {args.condition}, push {dv:.2f} m/s, trial {trial} (seed {seed})")
    cmd = CONDITIONS[args.condition]
    left = rollout_frames(args.before, cmd, dv, seed, f"before: {Path(args.before).name}")
    right = rollout_frames(args.after, cmd, dv, seed, f"after: {Path(args.after).name}")
    n = max(len(left), len(right))
    left += [left[-1]] * (n - len(left))
    right += [right[-1]] * (n - len(right))
    frames = []
    for a, b in zip(left, right, strict=True):
        f = Image.new("RGB", (2 * W, H))
        f.paste(a, (0, 0))
        f.paste(b, (W, 0))
        frames.append(f.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    frames += [frames[-1]] * 20  # hold the final frame for 1.2 s
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ms = int(1000 * STRIDE * CTRL_DT)
    frames[0].save(
        args.out, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True
    )
    print(f"wrote {args.out} ({len(frames)} frames, {Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
