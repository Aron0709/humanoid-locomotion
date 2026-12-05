"""Load a trained PPO policy (with its VecNormalize statistics) as a plain controller."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO


class PPOPolicy:
    def __init__(self, path: str) -> None:
        p = Path(path)
        run_dir = p if p.is_dir() else p.parent
        zip_path = p if p.is_file() else self._latest(run_dir)
        self.model = PPO.load(str(zip_path), device="cpu")
        self.zip_path = zip_path
        self.obs_mean: np.ndarray | None = None
        self.obs_var: np.ndarray | None = None
        self.clip = 10.0
        norm = run_dir / "vecnormalize.pkl"
        if norm.exists():
            with norm.open("rb") as f:
                vn = pickle.load(f)
            self.obs_mean, self.obs_var = vn.obs_rms.mean, vn.obs_rms.var
            self.clip = vn.clip_obs

    @staticmethod
    def _latest(run_dir: Path) -> Path:
        final = run_dir / "final.zip"
        if final.exists():
            return final
        ckpts = sorted(run_dir.glob("ppo_*_steps.zip"), key=lambda q: int(q.stem.split("_")[1]))
        if not ckpts:
            raise FileNotFoundError(f"no checkpoint in {run_dir}")
        return ckpts[-1]

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_mean is not None and self.obs_var is not None:
            z = (obs - self.obs_mean) / np.sqrt(self.obs_var + 1e-8)
            obs = np.clip(z, -self.clip, self.clip)
        action, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        return np.asarray(action, dtype=np.float32)
