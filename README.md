# humanoid-locomotion

Unitree G1 humanoid walking, push recovery and whole-body balance in MuJoCo.

> **Status: in progress (session 1 of several).** What exists today: the G1 model pipeline, a
> PD stance, a Gymnasium walking env with a gait clock and optional pushes, two hand-written
> balance baselines with a measured push-survival sweep, and a first ~12 min CPU PPO run.
> The PPO policy does **not** walk yet. All numbers below were measured in this repo; nothing is
> copied from papers.

## Robot model and licence

The robot is `unitree_g1` from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
fetched at a pinned commit by `scripts/fetch_model.sh` into `third_party/` (gitignored, not
redistributed here). The G1 model is © Unitree Robotics and distributed under the BSD-3-Clause
licence (see `third_party/mujoco_menagerie/unitree_g1/LICENSE` after fetching). The code in this
repository is MIT.

Changes made at load time (`src/humanoid_locomotion/model.py`, via `MjSpec`, the XML is untouched):

* only the 8 foot spheres collide with the floor (mesh colliders off; falls are detected from the
  pelvis height and tilt). The sim runs at ~50k physics steps/s on one core;
* the uniform kp=500 servos are replaced by per-joint PD gains. The ankles need kp ≳ 300: with
  kp=150 the PD stance tips over by itself within 10 s (the summed ankle stiffness must exceed
  the inverted-pendulum stiffness m·g·h ≈ 240 N·m/rad);
* a crouched stance (knees 0.67 rad, pelvis at 0.755 m) replaces the straight-legged keyframe.

## Environment

`G1WalkEnv` (`src/humanoid_locomotion/env.py`), 50 Hz policy / 500 Hz physics.

* **Action (15):** joint-target offsets (±0.25 rad) on the 12 leg and 3 waist joints, added to
  the stance; the arms are held by PD.
* **Observation (59):** pelvis angular velocity, projected gravity, command (vx, vy, wz), joint
  positions/velocities, previous action, gait clock (sin, cos), pelvis height, heading-frame
  velocity.
* **Reward:** velocity tracking, upright, pelvis height, alive bonus, contact pattern matching the
  gait clock (0.8 s stride, both feet down for a zero command), swing-foot height, action-rate,
  torque and vertical-velocity penalties.
* **Pushes (`EnvConfig(pushes=True)`):** every 3–6 s an instantaneous horizontal pelvis velocity
  change of 0.5–1× `max_push` (default 0.5 m/s) in a random direction.
* **Randomization:** floor friction 0.6–1.2, link masses ±10 %, initial joint noise ±0.05 rad,
  observation noise σ=0.01.

## Results so far

### Baseline push survival (standing, zero command)

Protocol (`g1-eval`): stand 1 s, one instantaneous push of size Δv in a uniformly random
horizontal direction, survive = no fall within 4 s. 20 trials per cell, with randomization on.

| Δv (m/s) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| `pd_stand` (PD holds stance) | 50 % | 35 % | 5 % | 0 % | 0 % |
| `ankle_hip` (tilt feedback to ankle + hip pitch) | 100 % | 100 % | 50 % | 0 % | 0 % |

Pure PD is only marginally stable once masses and initial joints are randomized (half the
unpushed episodes fall). Feeding back torso pitch and pitch rate into the ankle and hip pitch
(gains from a small grid search: k_tilt=2, k_rate=0.2, hip/ankle ratio 0.5) makes standing
reliable and roughly doubles the push that can be absorbed, but with no stepping nothing
survives 0.6 m/s. Recovering from larger pushes needs a stepping strategy, which is what the
learned policy is for.

### PPO (first run)

Walking env, pushes off during training, 2 envs, 2 torch threads, ~1.2k env steps/s on CPU.
The run was stopped after ~12 min at **684k steps** (checkpoint `ppo_650000_steps.zip`).

* Training `ep_len_mean` rose from ~110 steps (first iterations) to ~950–990 of 1000.
* Evaluated (`g1-eval --walk`, 5 episodes, random commands): mean episode length 1000/1000,
  but mean |vx error| 0.36 m/s. Commanded at 0.3 and 0.6 m/s it moves < 0.01 m/s:
  **the policy has learned to stand, not to walk** (standing optimum of the velocity reward).
* As a by-product it is the best stander so far. Push survival, same protocol, 10 trials:

| Δv (m/s) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| PPO @ 650k steps | 100 % | 100 % | 80 % | 20 % | 0 % |

## Usage

```bash
python3.12 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch  # CPU torch
.venv/bin/pip install -e ".[dev]"
bash scripts/fetch_model.sh

# baselines and evaluation
.venv/bin/g1-eval --controller ankle_hip --trials 20
.venv/bin/g1-eval --controller runs/ppo_walk --walk

# training (2 envs, 2 torch threads; resume from a checkpoint with --resume)
.venv/bin/g1-train --out runs/ppo_walk --steps 5000000
.venv/bin/g1-train --out runs/ppo_walk --resume runs/ppo_walk/ppo_XXXX_steps.zip

# live viewer (macOS needs mjpython); P pushes the robot, arrows change the command
.venv/bin/mjpython scripts/view.py --controller ankle_hip --auto-push 3
.venv/bin/mjpython scripts/view.py --controller runs/ppo_walk --vx 0.5
```

Tests (`pytest -q`, < 2 s, no training) check model loading, the collision setup, the PD stance,
env reset/step and observation shape, pushes and the gait clock.

## Roadmap

* get a walking PPO policy (longer training, reward tuning for foot clearance and stepping);
* train with pushes on and compare push survival against the baselines above, standing and walking;
* whole-body balance: let the policy use the arms (currently PD-held);
* rough terrain and a push-recovery edge-case study.
