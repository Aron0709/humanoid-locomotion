"""Unitree G1 model loading (MuJoCo Menagerie), stance keyframe and PD gains.

The MJCF is fetched by scripts/fetch_model.sh into third_party/ (not vendored). On load we:
  * keep only the foot spheres as colliders (the mesh colliders are dropped: no self-collision
    is needed and falls are detected from the pelvis height), which makes stepping ~5x faster;
  * replace the menagerie's uniform kp=500 position servos with per-joint PD gains;
  * add a "crouch" stance with bent knees, which is a better starting point for walking than the
    menagerie's straight-legged "stand" keyframe.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE_DIR = Path(os.environ.get("MENAGERIE_DIR", ROOT / "third_party" / "mujoco_menagerie"))
SCENE_XML = MENAGERIE_DIR / "unitree_g1" / "scene.xml"

LEG_JOINTS = [
    f"{side}_{j}_joint"
    for side in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = [
    f"{side}_{j}_joint"
    for side in ("left", "right")
    for j in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
ALL_JOINTS = LEG_JOINTS + WAIST_JOINTS + ARM_JOINTS
# joints driven by the policy (legs + waist); the arms are held by PD at their stance pose
POLICY_JOINTS = LEG_JOINTS + WAIST_JOINTS
N_ACT = len(POLICY_JOINTS)
FEET_SITES = ("left_foot", "right_foot")
PELVIS = "pelvis"
TORSO = "torso_link"

# Stance: slightly bent knees, arms relaxed at the sides (radians).
STANCE: dict[str, float] = {
    "left_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312,
    "right_knee_joint": 0.669,
    "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_elbow_joint": 1.28,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_elbow_joint": 1.28,
}
STANCE_HEIGHT = 0.755  # m, pelvis height in the crouched stance (feet flat)


def _gains(name: str) -> tuple[float, float]:
    """(kp, kd) per joint. The ankles must be stiffer than the pendulum stiffness m*g*h
    (~240 N m/rad summed over both ankles) with margin, or the PD stance slowly tips over
    (measured: kp=150 falls within 10 s, kp=300 stands)."""
    if "knee" in name:
        return 200.0, 5.0
    if "hip" in name:
        return 150.0, 4.0
    if "ankle" in name:
        return 300.0, 6.0
    if "waist" in name:
        return 200.0, 5.0
    if "wrist" in name:
        return 20.0, 0.5
    return 40.0, 1.0  # shoulder / elbow


def model_available() -> bool:
    return SCENE_XML.exists()


def load_model() -> mujoco.MjModel:
    if not model_available():
        raise FileNotFoundError(f"{SCENE_XML} missing: run scripts/fetch_model.sh first")
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    for geom in spec.geoms:
        if geom.name == "floor":
            continue
        is_foot = geom.type == mujoco.mjtGeom.mjGEOM_SPHERE and geom.priority == 1
        if not is_foot:
            geom.contype = 0
            geom.conaffinity = 0
    for act in spec.actuators:
        kp, kd = _gains(act.target)
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kd
    model = spec.compile()
    return model


def joint_qpos_adr(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    return np.array([model.jnt_qposadr[model.joint(n).id] for n in names])


def joint_dof_adr(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    return np.array([model.jnt_dofadr[model.joint(n).id] for n in names])


def actuator_ids(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Actuator index for each joint name (menagerie names actuators after their joints)."""
    return np.array([model.actuator(n).id for n in names])


def stance_qpos(model: mujoco.MjModel) -> np.ndarray:
    q = model.qpos0.copy()
    q[2] = STANCE_HEIGHT
    q[3:7] = (1.0, 0.0, 0.0, 0.0)
    for name, val in STANCE.items():
        q[model.jnt_qposadr[model.joint(name).id]] = val
    return q


def stance_ctrl(model: mujoco.MjModel) -> np.ndarray:
    ctrl = np.zeros(model.nu)
    for a in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
        ctrl[a] = STANCE.get(jname, 0.0)
    return ctrl
