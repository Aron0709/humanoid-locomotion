"""Tests for the session-2 additions: reference gait, air-time reward, gain randomization,
deterministic push trials, GIF episode rule and the viewer's headless loop."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from humanoid_locomotion.baseline import AnkleHipBalance
from humanoid_locomotion.env import EnvConfig, G1WalkEnv
from humanoid_locomotion.evaluate import pick_gif_episode, push_direction, push_trial
from tests.conftest import requires_model

ROOT = Path(__file__).resolve().parents[1]


@requires_model
def test_reference_gait_off_when_standing() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0, 0, 0), randomize=False))
    env.reset(seed=0)
    for _ in range(40):
        env.step(np.zeros(env.action_space.shape))
        assert np.all(env.reference_offset() == 0.0)
        assert env.stance_mask().all()


@requires_model
def test_reference_gait_alternates_and_keeps_foot_flat() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0.4, 0, 0), randomize=False))
    env.reset(seed=0)
    left_up, right_up = [], []
    for _ in range(40):  # one gait period
        env.step(np.zeros(env.action_space.shape))
        off = env.reference_offset()
        hl, hr = off[env.ref_idx[0]], off[env.ref_idx[1]]
        # hip + knee + ankle offsets cancel: the sole stays parallel to the pelvis
        assert abs(hl.sum()) < 1e-12 and abs(hr.sum()) < 1e-12
        assert not (np.any(hl) and np.any(hr))  # never both legs in swing
        left_up.append(bool(np.any(hl)))
        right_up.append(bool(np.any(hr)))
        mask = env.stance_mask()
        if np.any(hl):
            assert not mask[0]
        if np.any(hr):
            assert not mask[1]
    assert any(left_up) and any(right_up)


@requires_model
def test_air_time_reward_zero_when_standing() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0, 0, 0), randomize=False))
    env.reset(seed=0)
    for _ in range(50):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        assert info["terms"]["air_time"] == 0.0


@requires_model
def test_kp_randomization_scales_and_restores_gains() -> None:
    env = G1WalkEnv(EnvConfig(randomize_kp=0.2))
    env.reset(seed=3)
    ratio = env.model.actuator_gainprm[:, 0] / env.base_gain
    assert np.all((ratio >= 0.8 - 1e-9) & (ratio <= 1.2 + 1e-9)) and np.ptp(ratio) > 0
    # the PD stays a PD: bias kp equals -gain kp after scaling
    assert np.allclose(env.model.actuator_biasprm[:, 1], -env.model.actuator_gainprm[:, 0])
    env.cfg.randomize_kp = 0.0
    env.reset(seed=3)
    assert np.allclose(env.model.actuator_gainprm[:, 0], env.base_gain)


@requires_model
def test_push_trial_is_deterministic() -> None:
    env = G1WalkEnv(EnvConfig(fixed_command=(0, 0, 0)))
    ctrl = AnkleHipBalance()
    a = push_trial(ctrl, env, 0.4, 1234)
    b = push_trial(ctrl, env, 0.4, 1234)
    assert a == b
    assert push_direction(7) == push_direction(7) != push_direction(8)


def test_pick_gif_episode_rule() -> None:
    sweep = {
        "cells": {
            "old": {
                "walk": {"survived": {"0.20": [1, 1, 1], "0.40": [1, 0, 0], "0.60": [0, 0, 0]}}
            },
            "new": {
                "walk": {"survived": {"0.20": [1, 1, 1], "0.40": [1, 1, 1], "0.60": [0, 1, 1]}}
            },
        }
    }
    # gaps: 0.2 -> 0, 0.4 -> 2/3, 0.6 -> 2/3: tie, the smaller push wins; first trial with
    # old fell and new survived is trial 1
    assert pick_gif_episode(sweep, "old", "new", "walk") == (0.4, 1)
    with pytest.raises(ValueError):
        pick_gif_episode(sweep, "new", "old", "walk")


@requires_model
def test_viewer_loop_runs_headless(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("view", ROOT / "scripts" / "view.py")
    assert spec is not None and spec.loader is not None
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    loop = view.ViewerLoop("ankle_hip", 0.0, 0.2, 0.0)
    loop.on_key(view.KEY_UP)
    assert loop.env.command[0] == pytest.approx(0.1)
    loop.on_key(view.KEY_SPACE)
    loop.on_key(ord("P"))
    for _ in range(50):
        loop.step()
    assert loop.env.pushes_applied == 1 and loop.falls == 0


@requires_model
@pytest.mark.parametrize("name", ["ppo_walk", "ppo_push"])
def test_trained_policy_loads_and_acts(name: str) -> None:
    from humanoid_locomotion.policy import PPOPolicy

    if not (ROOT / "models" / name).exists():
        pytest.skip("no trained model")
    pol = PPOPolicy(str(ROOT / "models" / name))
    env = G1WalkEnv(EnvConfig(fixed_command=(0.4, 0, 0)))
    obs, _ = env.reset(seed=0)
    for _ in range(25):
        a = pol.act(obs)
        assert a.shape == env.action_space.shape
        obs, _, term, _, _ = env.step(a)
        assert not term


def test_results_json_is_well_formed() -> None:
    path = ROOT / "results" / "push_sweep.json"
    if not path.exists():
        pytest.skip("no sweep results")
    sweep = json.loads(path.read_text())
    for by_cond in sweep["cells"].values():
        for cell in by_cond.values():
            for dv, trials in cell["survived"].items():
                assert len(trials) == sweep["trials"]
                assert cell["survival"][dv] == pytest.approx(np.mean(trials))
