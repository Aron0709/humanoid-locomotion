"""PPO training (stable-baselines3). CPU-friendly defaults: 2 envs, 2 torch threads."""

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
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pushes", action="store_true")
    ap.add_argument("--resume", default=None, help="checkpoint .zip to continue from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(pushes=args.pushes)
    raw = make_vec_env(
        G1WalkEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={"config": cfg},
        vec_env_cls=SubprocVecEnv if args.n_envs > 1 else None,
    )
    vecnorm_path = out / "vecnormalize.pkl"
    if args.resume and vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), raw)
    else:
        venv = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if args.resume:
        model = PPO.load(args.resume, env=venv, device="cpu")
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=2048,
            batch_size=512,
            n_epochs=5,
            learning_rate=3e-4,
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
