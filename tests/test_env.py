import numpy as np

from humanoid_locomotion.baseline import AnkleHipBalance, PDStand
from humanoid_locomotion.env import OBS_DIM, EnvConfig, G1WalkEnv, quat_rotate_inverse
from tests.conftest import requires_model


def test_quat_rotate_inverse_identity_and_yaw() -> None:
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(quat_rotate_inverse(np.array([1.0, 0, 0, 0]), v), v)
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # +90 deg yaw
    assert np.allclose(quat_rotate_inverse(q, np.array([1.0, 0, 0])), [0, -1, 0])


@requires_model
def test_reset_and_step_shapes() -> None:
    env = G1WalkEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) == env.observation_space.shape
    assert obs.dtype == np.float32
    for _ in range(10):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (OBS_DIM,)
        assert np.isfinite(obs).all() and np.isfinite(r)
        assert "terms" in info


@requires_model
def test_baseline_stands_without_push() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0, 0, 0), randomize=False, obs_noise=False))
    for ctrl in (PDStand(), AnkleHipBalance()):
        obs, _ = env.reset(seed=0)
        for _ in range(100):
            obs, _, term, _, _ = env.step(ctrl.act(obs))
            assert not term


@requires_model
def test_pushes_are_applied() -> None:
    env = G1WalkEnv(EnvConfig(pushes=True, push_interval=(0.1, 0.2)))
    obs, _ = env.reset(seed=1)
    for _ in range(20):
        obs, _, term, trunc, info = env.step(np.zeros(env.action_space.shape))
    assert info["pushes"] >= 1


@requires_model
def test_gait_clock_alternates_feet() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0.5, 0, 0), randomize=False))
    env.reset(seed=0)
    masks = []
    for _ in range(40):  # one gait period
        env.step(np.zeros(env.action_space.shape))
        masks.append(env.stance_mask())
    m = np.array(masks)
    assert (m[:, 0] & ~m[:, 1]).any() and (m[:, 1] & ~m[:, 0]).any()
