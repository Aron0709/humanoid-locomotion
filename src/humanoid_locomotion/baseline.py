"""Hand-written baseline controllers that act through the same action interface as the policy.

* ``PDStand``: zero action, i.e. pure joint PD holding the crouched stance.
* ``AnkleHipBalance``: PD stance plus an ankle/hip strategy: torso tilt and tilt rate (from the
  observation) are fed back into ankle pitch/roll and hip pitch/roll offsets, moving the centre
  of pressure under the falling centre of mass. No stepping, so large pushes still win.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from humanoid_locomotion.model import N_ACT, POLICY_JOINTS


class Controller(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray: ...


class PDStand:
    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(N_ACT, dtype=np.float32)


class AnkleHipBalance:
    """Sagittal ankle/hip strategy. Gains picked by a small grid search (see README); roll
    feedback is off by default because it did not help in that search."""

    def __init__(
        self, k_tilt: float = 2.0, k_rate: float = 0.2, hip_ratio: float = 0.5, k_roll: float = 0.0
    ) -> None:
        self.k_tilt, self.k_rate, self.hip_ratio, self.k_roll = k_tilt, k_rate, hip_ratio, k_roll
        idx = {n: i for i, n in enumerate(POLICY_JOINTS)}
        self.ankle_pitch = [idx["left_ankle_pitch_joint"], idx["right_ankle_pitch_joint"]]
        self.ankle_roll = [idx["left_ankle_roll_joint"], idx["right_ankle_roll_joint"]]
        self.hip_pitch = [idx["left_hip_pitch_joint"], idx["right_hip_pitch_joint"]]

    def act(self, obs: np.ndarray) -> np.ndarray:
        ang = obs[0:3] / 0.25  # body-frame angular velocity (obs is scaled by 0.25)
        grav = obs[3:6]  # projected gravity; x > 0 when the pelvis pitches forward
        u = self.k_tilt * grav[0] + self.k_rate * ang[1]
        a = np.zeros(N_ACT)
        a[self.ankle_pitch] = u
        a[self.hip_pitch] = self.hip_ratio * u
        a[self.ankle_roll] = self.k_roll * grav[1]
        return np.clip(a, -1.0, 1.0).astype(np.float32)
