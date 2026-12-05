import mujoco
import numpy as np

from humanoid_locomotion.model import (
    FEET_SITES,
    N_ACT,
    POLICY_JOINTS,
    load_model,
    stance_ctrl,
    stance_qpos,
)
from tests.conftest import requires_model


@requires_model
def test_model_loads_with_expected_actuators() -> None:
    m = load_model()
    assert m.nu == 29
    assert N_ACT == len(POLICY_JOINTS) == 15
    for s in FEET_SITES:
        m.site(s)


@requires_model
def test_only_feet_and_floor_collide() -> None:
    m = load_model()
    colliding = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    assert len(colliding) == 1 + 8  # floor + 4 spheres per foot


@requires_model
def test_pd_stance_holds_for_two_seconds() -> None:
    m = load_model()
    d = mujoco.MjData(m)
    d.qpos[:] = stance_qpos(m)
    d.ctrl[:] = stance_ctrl(m)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert d.qpos[2] > 0.7
    assert np.linalg.norm(d.qpos[:2]) < 0.1
