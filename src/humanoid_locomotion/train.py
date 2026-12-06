"""PPO training (stable-baselines3). CPU-friendly defaults: 4 envs, 2 torch threads.

Fine-tuning: ``--resume path/to/ckpt.zip`` loads the weights and the VecNormalize statistics
saved next to the checkpoint; ``--out`` may point to a new run directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_locomotion.env import EnvConfig, G1WalkEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ppo_walk")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pushes", action="store_true")
    ap.add_argument("--max-push", type=float, default=0.5, help="m/s, largest training push")
    ap.add_argument("--push-interval", default="3,6", help="s, min,max time between pushes")
    ap.add_argument("--randomize-kp", type=float, default=0.0, help="+- PD gain randomization")
    ap.add_argument("--ref-amp", type=float, default=0.25, help="reference gait amplitude, rad")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--resume", default=None, help="checkpoint .zip to continue from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = (float(x) for x in args.push_interval.split(","))
    cfg = EnvConfig(
        pushes=args.pushes,
        max_push=args.max_push,
        push_interval=(lo, hi),
        push_range=(0.25, 1.0),
        randomize_kp=args.randomize_kp,
        ref_gait_amp=args.ref_amp,
    )
    raw = make_vec_env(
        G1WalkEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={"config": cfg},
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None,
    )
    vecnorm_path = out / "vecnormalize.pkl"
    src_norm = Path(args.resume).parent / "vecnormalize.pkl" if args.resume else None
    if src_norm is not None and src_norm.exists():
        venv = VecNormalize.load(str(src_norm), raw)
    else:
        venv = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if args.resume:
        model = PPO.load(
            args.resume, env=venv, device="cpu", custom_objects={"learning_rate": args.lr}
        )
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=2048,
            batch_size=512,
            n_epochs=5,
            learning_rate=args.lr,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs={"net_arch": [256, 128], "log_std_init": -1.0},
            device="cpu",
            seed=args.seed,
            verbose=1,
        )

    class SaveNorm(CheckpointCallback):
        def _on_step(self) -> bool:
            if self.n_calls % self.save_freq == 0:
                venv.save(str(vecnorm_path))
            return super()._on_step()

    cb = SaveNorm(save_freq=max(50_000 // args.n_envs, 1), save_path=str(out), name_prefix="ppo")
    model.learn(args.steps, callback=cb, reset_num_timesteps=args.resume is None)
    model.save(str(out / "final"))
    venv.save(str(vecnorm_path))


if __name__ == "__main__":
    main()
