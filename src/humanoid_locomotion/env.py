"""Gymnasium environment: Unitree G1 tracks a planar velocity command with a gait clock.

Action: joint-target offsets for the 12 leg + 3 waist joints, added to the crouched stance and
sent to the PD servos (arms are held at the stance by PD). Policy runs at 50 Hz, physics 500 Hz.

Observation (OBS_DIM = 59):
    pelvis angular velocity (3, body frame), projected gravity (3), command vx, vy, wz (3),
    joint pos - stance (15), joint vel (15), previous action (15), gait clock sin/cos (2),
    pelvis height (1), pelvis linear velocity (2, heading frame)

Optional random pushes: an instantaneous change of the pelvis horizontal velocity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from humanoid_locomotion.model import (
    FEET_SITES,
    N_ACT,
    POLICY_JOINTS,
    STANCE_HEIGHT,
    actuator_ids,
    joint_dof_adr,
    joint_qpos_adr,
    load_model,
    stance_ctrl,
    stance_qpos,
)

SIM_DT = 0.002
DECIMATION = 10
CTRL_DT = SIM_DT * DECIMATION
OBS_DIM = 3 + 3 + 3 + N_ACT * 3 + 2 + 1 + 2
FALL_HEIGHT = 0.5  # m, pelvis
FALL_TILT = 0.8  # rad
CMD_LOW = np.array([-0.2, -0.1, -0.3])
CMD_HIGH = np.array([0.7, 0.1, 0.3])
SWING_HEIGHT = 0.08  # m, target foot clearance at mid-swing
MIN_CMD = 0.05  # commands with norm below this count as "stand still"
# Reference stepping pattern: during a leg's swing half of the gait clock, hip pitch, knee and
# ankle pitch targets are offset by (-1, +2, -1) * amp * sin(swing phase), which lifts the foot
# while keeping the sole roughly parallel to the floor. The policy acts as a residual on top.
REF_GAIT_SHAPE = (-1.0, 2.0, -1.0)


@dataclass
class EnvConfig:
    pushes: bool = False
    max_push: float = 0.5  # m/s, horizontal velocity change applied to the pelvis
    push_interval: tuple[float, float] = (3.0, 6.0)  # s
    max_steps: int = 1000  # 20 s
    action_scale: float = 0.25  # rad
    gait_period: float = 0.8  # s, full stride (two steps)
    push_range: tuple[float, float] = (0.5, 1.0)  # push size as a fraction of max_push
    fixed_command: tuple[float, float, float] | None = None
    zero_command_prob: float = 0.1
    ref_gait_amp: float = 0.25  # rad, reference stepping amplitude (0 = no reference)
    lin_vel_sigma: float = 0.15  # (m/s)^2, width of the velocity-tracking kernel
    air_time_target: float = 0.3  # s, rewarded swing duration per step
    randomize: bool = True  # friction / mass / init noise
    randomize_kp: float = 0.0  # +- fraction of PD-gain randomization per episode
    obs_noise: bool = True
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "lin_vel": 3.0,
            "ang_vel": 0.5,
            "alive": 0.2,
            "upright": 0.5,
            "height": 0.3,
            "contact": 0.6,
            "swing_height": 0.3,
            "air_time": 1.0,
            "action_rate": 0.01,
            "torque": 2e-5,
            "lin_vel_z": 0.2,
        }
    )


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector v into the frame of unit quaternion q (w, x, y, z)."""
    w, xyz = q[0], q[1:]
    return v * (2 * w * w - 1) - np.cross(xyz, v) * 2 * w + xyz * np.dot(xyz, v) * 2


def yaw_of(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class G1WalkEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": [], "render_fps": int(1 / CTRL_DT)}

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.cfg = config or EnvConfig()
        self.model = load_model()
        self.model.opt.timestep = SIM_DT
        self.data = mujoco.MjData(self.model)
        self.qadr = joint_qpos_adr(self.model, POLICY_JOINTS)
        self.dadr = joint_dof_adr(self.model, POLICY_JOINTS)
        self.act_ids = actuator_ids(self.model, POLICY_JOINTS)
        self.q0 = stance_qpos(self.model)
        self.ctrl0 = stance_ctrl(self.model)
        self.default_q = self.q0[self.qadr].copy()
        self.foot_site = [self.model.site(s).id for s in FEET_SITES]
        self.foot_body = [self.model.site_bodyid[s] for s in self.foot_site]
        self.floor_geom = self.model.geom("floor").id
        self.base_friction = self.model.geom_friction.copy()
        self.base_mass = self.model.body_mass.copy()
        self.base_gain = self.model.actuator_gainprm[:, 0].copy()
        self.base_bias = self.model.actuator_biasprm[:, 1:3].copy()
        idx = {n: i for i, n in enumerate(POLICY_JOINTS)}
        self.ref_idx = [
            [idx[f"{side}_{j}_joint"] for j in ("hip_pitch", "knee", "ankle_pitch")]
            for side in ("left", "right")
        ]
        self.air_time = np.zeros(2)
        self.last_contacts = np.ones(2, dtype=bool)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N_ACT,), np.float32)
        self.command = np.zeros(3)
        self.prev_action = np.zeros(N_ACT)
        self.steps = 0
        self.phase = 0.0
        self.next_push = np.inf
        self.pushes_applied = 0

    # ------------------------------------------------------------------ helpers
    def _sample_command(self) -> np.ndarray:
        if self.cfg.fixed_command is not None:
            return np.array(self.cfg.fixed_command, dtype=float)
        if self.np_random.random() < self.cfg.zero_command_prob:
            return np.zeros(3)
        return self.np_random.uniform(CMD_LOW, CMD_HIGH)

    def _schedule_push(self) -> None:
        lo, hi = self.cfg.push_interval
        self.next_push = self.steps + self.np_random.uniform(lo, hi) / CTRL_DT

    def apply_push(self, dv_xy: np.ndarray) -> None:
        self.data.qvel[0:2] += dv_xy
        self.pushes_applied += 1

    def foot_contacts(self) -> np.ndarray:
        c = np.zeros(2, dtype=bool)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            for k, b in enumerate(self.foot_body):
                if self.model.geom_bodyid[con.geom1] == b or self.model.geom_bodyid[con.geom2] == b:
                    c[k] = True
        return c

    def moving(self) -> bool:
        return bool(np.linalg.norm(self.command) >= MIN_CMD)

    def stance_mask(self) -> np.ndarray:
        """Desired contact per foot from the gait clock (zero command: both feet down).
        Left foot swings while sin(phase) < 0, right foot while sin(phase) > 0."""
        if not self.moving():
            return np.ones(2, dtype=bool)
        s = np.sin(2 * np.pi * self.phase)
        return np.array([s >= 0.0, s <= 0.0])

    def reference_offset(self) -> np.ndarray:
        """Joint-target offset of the reference stepping pattern (zero when standing still)."""
        off = np.zeros(N_ACT)
        if not self.moving() or self.cfg.ref_gait_amp == 0.0:
            return off
        s = np.sin(2 * np.pi * self.phase)
        lift = (max(0.0, -s), max(0.0, s))  # left swings on the negative half-wave
        for leg in range(2):
            for j, k in zip(self.ref_idx[leg], REF_GAIT_SHAPE, strict=True):
                off[j] = k * self.cfg.ref_gait_amp * lift[leg]
        return off

    def _obs(self) -> np.ndarray:
        d = self.data
        quat = d.qpos[3:7]
        ang = d.qvel[3:6]  # free joint angular velocity is already in the body frame
        grav = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        yaw = yaw_of(quat)
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = d.qvel[0], d.qvel[1]
        v_head = np.array([c * vx + s * vy, -s * vx + c * vy])
        obs = np.concatenate(
            [
                ang * 0.25,
                grav,
                self.command,
                d.qpos[self.qadr] - self.default_q,
                d.qvel[self.dadr] * 0.05,
                self.prev_action,
                [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)],
                [d.qpos[2] - STANCE_HEIGHT],
                v_head,
            ]
        )
        if self.cfg.obs_noise:
            obs = obs + self.np_random.normal(0.0, 0.01, obs.shape)
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q0
        if self.cfg.randomize:
            d.qpos[self.qadr] += self.np_random.uniform(-0.05, 0.05, N_ACT)
            m.geom_friction[self.floor_geom, 0] = self.np_random.uniform(0.6, 1.2)
            m.body_mass[:] = self.base_mass * self.np_random.uniform(0.9, 1.1, m.nbody)
        if self.cfg.randomize_kp > 0.0:
            r = self.cfg.randomize_kp
            scale = self.np_random.uniform(1.0 - r, 1.0 + r, m.nu)
            m.actuator_gainprm[:, 0] = self.base_gain * scale
            m.actuator_biasprm[:, 1:3] = self.base_bias * scale[:, None]
        else:
            m.actuator_gainprm[:, 0] = self.base_gain
            m.actuator_biasprm[:, 1:3] = self.base_bias
        d.ctrl[:] = self.ctrl0
        mujoco.mj_forward(m, d)
        self.command = self._sample_command()
        self.prev_action = np.zeros(N_ACT)
        self.steps = 0
        self.pushes_applied = 0
        self.air_time = np.zeros(2)
        self.last_contacts = np.ones(2, dtype=bool)
        self.phase = float(self.np_random.random()) if self.cfg.randomize else 0.0
        self.next_push = np.inf
        if self.cfg.pushes:
            self._schedule_push()
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        target = self.default_q + self.reference_offset() + self.cfg.action_scale * a
        d.ctrl[self.act_ids] = target
        if self.cfg.pushes and self.steps >= self.next_push:
            ang = self.np_random.uniform(0, 2 * np.pi)
            mag = self.np_random.uniform(*self.cfg.push_range) * self.cfg.max_push
            self.apply_push(mag * np.array([np.cos(ang), np.sin(ang)]))
            self._schedule_push()
        for _ in range(DECIMATION):
            mujoco.mj_step(m, d)
        self.steps += 1
        self.phase = (self.phase + CTRL_DT / self.cfg.gait_period) % 1.0

        reward, terms = self._reward(a)
        self.prev_action = a
        height = d.qpos[2]
        grav = quat_rotate_inverse(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt = float(np.arccos(np.clip(-grav[2], -1.0, 1.0)))
        terminated = bool(height < FALL_HEIGHT or tilt > FALL_TILT)
        truncated = self.steps >= self.cfg.max_steps
        info = {"terms": terms, "fell": terminated, "pushes": self.pushes_applied}
        return self._obs(), reward, terminated, truncated, info

    def _reward(self, a: np.ndarray) -> tuple[float, dict[str, float]]:
        d, w = self.data, self.cfg.reward_weights
        quat = d.qpos[3:7]
        yaw = yaw_of(quat)
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = d.qvel[0], d.qvel[1]
        v_head = np.array([c * vx + s * vy, -s * vx + c * vy])
        lin_err = float(np.sum((v_head - self.command[:2]) ** 2))
        ang_err = float((d.qvel[5] - self.command[2]) ** 2)
        grav = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        contacts = self.foot_contacts()
        desired = self.stance_mask()
        # feet air time (legged_gym style): on touchdown, reward the swing duration in excess
        # of a target; only for non-zero commands so standing still is not penalized.
        self.air_time += CTRL_DT
        touchdown = contacts & ~self.last_contacts
        air_reward = float(np.sum((self.air_time - self.cfg.air_time_target) * touchdown))
        air_reward = min(air_reward, 0.2)
        self.air_time[contacts] = 0.0
        self.last_contacts = contacts
        if not self.moving():
            air_reward = 0.0
        foot_z = np.array([d.site_xpos[sid][2] for sid in self.foot_site]) - 0.033
        swing = ~desired
        swing_err = float(np.sum(swing * (foot_z - SWING_HEIGHT) ** 2))
        terms = {
            "lin_vel": np.exp(-lin_err / self.cfg.lin_vel_sigma),
            "ang_vel": np.exp(-ang_err / 0.1),
            "alive": 1.0,
            "upright": np.exp(-float(np.sum(grav[:2] ** 2)) / 0.05),
            "height": np.exp(-((d.qpos[2] - STANCE_HEIGHT) ** 2) / 0.005),
            "contact": float(np.mean(contacts == desired)),
            "swing_height": np.exp(-swing_err / 0.002) if swing.any() else 1.0,
            "air_time": air_reward / CTRL_DT,
            "action_rate": -float(np.sum((a - self.prev_action) ** 2)),
            "torque": -float(np.sum(d.actuator_force**2)),
            "lin_vel_z": -float(d.qvel[2] ** 2),
        }
        total = sum(w[k] * v for k, v in terms.items()) * CTRL_DT
        return float(total), {k: float(v) for k, v in terms.items()}
