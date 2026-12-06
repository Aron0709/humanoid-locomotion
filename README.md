# humanoid-locomotion

**A Unitree G1 humanoid in MuJoCo that learns to walk with PPO, and a push-recovery study against
hand-written ankle/hip balance baselines, standing and walking.**

> **Status: session 2.** The PPO policy now walks (session 1's policy only stood): commanded
> 0.2 / 0.4 / 0.6 m/s it walks at 0.17 / 0.38 / 0.54 m/s with no falls. Walking, it survives a
> sudden 0.6 m/s shove in 48 % of trials; a version fine-tuned with random pushes survives 86 %
> (and 74 % at 0.8 m/s, against 16 %). **But that push-trained policy can no longer stand
> still:** with a zero command it falls in 60 % of unpushed trials, so the best stander and the
> best push-recoverer are two different networks. Every number here was measured in this repo
> with fixed seeds; nothing is copied from papers.

![Unitree G1 walking at 0.4 m/s under the PPO policy](media/scene.png)

![Before / after while walking at 0.4 m/s: the same 0.8 m/s push. Left: the walking policy falls. Right: the push-trained policy steps and keeps walking](media/push_walk.gif)

*Walking at 0.4 m/s, one 0.8 m/s push (red "PUSH") in the same direction, same randomized robot.
Left: `models/ppo_walk` (trained without pushes) falls. Right: `models/ppo_push` (the same
network fine-tuned with random pushes) recovers.*

![Before / after while standing: the same 0.4 m/s push. Left: the ankle/hip baseline falls. Right: the walking PPO policy recovers](media/push_stand.gif)

*Standing, one 0.4 m/s push. Left: the hand-written ankle/hip baseline falls. Right:
`models/ppo_walk` recovers.*

**How the GIF episodes were picked** (`scripts/make_gif.py`, deterministic): in the push sweep,
take the push size with the largest survival gap after − before (ties: the smaller push), then
the lowest trial index in which "before" fell and "after" survived, and replay that trial with
the same seed and push direction. Both GIFs landed on trial 0. They illustrate one such
episode, not a typical one; the tables give the rates.

## Task

| | |
|---|---|
| Robot | Unitree G1 (29 DoF) from MuJoCo Menagerie, pinned commit `526cc49`; only the 8 foot spheres collide |
| Control | 50 Hz policy, 500 Hz physics. Action (15) = joint-target offsets (±0.25 rad) on the 12 leg + 3 waist joints, added to the crouched stance and to the reference stepping pattern; arms held by PD |
| Observation (59) | pelvis angular velocity, projected gravity, command (vx, vy, wz), joint positions / velocities, previous action, gait clock (sin, cos), pelvis height, heading-frame velocity |
| Commands | vx ∈ [−0.2, 0.7] m/s, vy ∈ [−0.1, 0.1] m/s, wz ∈ [−0.3, 0.3] rad/s; zero command with probability 0.1 |
| Randomization | floor friction 0.6–1.2, link masses ±10 %, initial joint noise ±0.05 rad, observation noise σ = 0.01 |
| Push | an instantaneous horizontal change Δv of the pelvis velocity in a uniformly random direction |

## Results

### Push survival (the edge case)

Protocol (`scripts/push_sweep.py`, raw per-trial outcomes in `results/push_sweep.json`): the
robot stands still or walks at 0.4 m/s for 1 s, gets one push of size Δv, and survives if the
pelvis stays above 0.5 m and tilts less than 0.8 rad for the next 4 s. **50 trials per cell.**
Trial t uses env seed t and a push direction drawn from its own generator seeded with t, so
every controller and every push size sees the same randomized robots, gait phases and push
directions.

**Standing (zero command)**

| Δv (m/s) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| `ankle_hip` baseline (tilt feedback to ankle + hip pitch) | 100 % | 100 % | 48 % | 0 % | 0 % |
| `models/ppo_walk` | 100 % | 100 % | **66 %** | **16 %** | 0 % |
| `models/ppo_push` | **40 %** | 38 % | 18 % | 4 % | 0 % |

**Walking (command vx = 0.4 m/s)**

| Δv (m/s) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| `ankle_hip` + reference stepping pattern | 0 % | 0 % | 0 % | 0 % | 0 % |
| `models/ppo_walk` | 100 % | 100 % | 82 % | 48 % | 16 % |
| `models/ppo_push` | 100 % | 100 % | **98 %** | **86 %** | **74 %** |

(Session 1, pure PD stance: 50 / 35 / 5 / 0 / 0 % standing, 20 trials, `results/pd_stand.json`.)

**Walking speed** (`scripts/sanity.py`, 5 × 10 s episodes per command, randomization on; mean
forward speed, and time survived when below 10 s):

| command vx (m/s) | 0.0 | 0.2 | 0.4 | 0.6 |
|---|---|---|---|---|
| `models/ppo_walk` | +0.00 m/s | 0.17 m/s | 0.38 m/s | 0.54 m/s |
| `models/ppo_push` | +0.11 m/s, **falls after 4.7 s on average** | 0.15 m/s | 0.32 m/s | 0.49 m/s |

**Honest reading**

- **Stepping beats ankle/hip balance, but only when the robot is allowed to step.** Standing,
  the walking policy absorbs more than the baseline at 0.4 m/s (66 vs 48 %) and is the only
  controller that ever survives 0.6 m/s (8 / 50). Nothing survives 0.8 m/s standing still.
- **Push training is a large win while walking** (0.8 m/s: 16 → 74 %, 0.6 m/s: 48 → 86 %), and
  a large loss while standing (unpushed: 100 → 40 %). The push-trained policy drifts forward at
  +0.11 m/s with a zero command and falls. Standing was only 10 % of its training commands, and
  it was not evaluated standing during training, so the regression went unnoticed until the
  sweep. It also tracks speed less well (0.32 vs 0.38 m/s at a 0.4 m/s command).
- **The walking baseline row is not a fair fight.** `ankle_hip` has no notion of walking; with
  a non-zero command the env adds the open-loop reference stepping pattern underneath it, and
  that alone falls in every trial. The row is there to show the reference gait is not a walking
  controller by itself, not as a competitor.
- 50 trials per cell: ±7 points (one standard error at 50 %) is noise.

## How it works

- **Model** (`src/humanoid_locomotion/model.py`). The Menagerie `unitree_g1/scene.xml` is loaded
  unmodified and changed at load time with `MjSpec`: only the 8 foot spheres collide, the
  uniform kp = 500 servos are replaced by per-joint PD gains (ankles need kp ≳ 300; the summed
  ankle stiffness must exceed the inverted-pendulum stiffness m·g·h ≈ 240 N·m/rad), and a
  crouched stance (knees 0.67 rad, pelvis at 0.755 m) replaces the straight-legged keyframe.
  The sim runs ~50k physics steps/s on one core.
- **Reference stepping pattern** (`G1WalkEnv.reference_offset`). With a non-zero command, the
  swing leg's hip pitch / knee / ankle pitch targets get (−1, +2, −1) × 0.25 rad × sin(swing
  phase), on a 0.8 s stride. The offsets sum to zero, so the sole stays roughly parallel to the
  pelvis. The policy is a residual on top; with a zero command there is no reference.
- **Reward** (`G1WalkEnv.step`): velocity tracking (weight 3.0, kernel width 0.15), yaw-rate
  tracking, upright, pelvis height, a small alive bonus (0.2), foot contacts matching the gait
  clock, swing-foot height (8 cm), feet air time (legged_gym style: on touchdown, swing time in
  excess of 0.3 s; off for a zero command), action-rate, torque and vertical-velocity penalties.
- **Training** (`src/humanoid_locomotion/train.py`, stable-baselines3 PPO, MLP 256-128, CPU).
  `models/ppo_walk`: 2.5 M steps fresh, then resumed to 5.75 M (~75 min wall clock in total),
  no pushes. `models/ppo_push`: `ppo_walk` resumed to 13.45 M steps (~52 min) with random
  training pushes on (`--pushes`, pushes of 0.25–1 × `--max-push` every few seconds). The run
  was cut off by a network outage before it wrote `final.zip`; the committed file is its last
  checkpoint (13,449,692 steps), and its exact CLI flags were not logged.
- **Baselines** (`src/humanoid_locomotion/baseline.py`). `pd_stand`: zero action. `ankle_hip`:
  torso pitch and pitch rate fed back into ankle pitch and hip pitch offsets (k_tilt = 2,
  k_rate = 0.2, hip/ankle ratio 0.5, picked by a small grid search in session 1).

## What failed and how I fixed it

1. **Session 1's PPO learned to stand, not walk.** After 684k steps it survived every episode
   but moved < 0.01 m/s when commanded 0.3 or 0.6 m/s (mean |vx error| 0.36 m/s,
   `results/ppo_session1.json`). Standing still collected the alive, upright, height and
   contact rewards and part of the narrow velocity kernel, so it was a strong local optimum.
   Fix (all at once, no ablation): a reference stepping pattern the policy refines instead of
   discovering stepping from scratch; velocity weight 1.5 → 3.0 with a wider kernel
   (0.1 → 0.15) so a partial speed match pays; alive bonus 0.5 → 0.2; a feet-air-time reward
   that pays only on touchdown after a real swing; a narrower command range (vx up to 0.7
   instead of 0.8, smaller lateral/yaw commands). After 2.5 M steps it walked; at 5.75 M it
   tracks 0.2–0.6 m/s within 0.03–0.06 m/s.
2. **The gait clock let both feet be "in swing" at once.** The desired-contact mask allowed a
   ±0.1 overlap around the phase switch, which did not match the reference pattern. Fixed to
   a clean half-and-half split, with a test that the reference never lifts both legs and that a
   lifted leg is always marked as swing.
3. **Push trials were not replayable.** Session 1 drew push directions from one generator for a
   whole sweep, so trial k at Δv = 0.4 got a different direction than trial k at 0.6, and a
   single episode could not be re-run for a GIF. Each trial now seeds its own push direction
   from the trial seed; a test checks the trial is bit-for-bit repeatable, and re-running two
   cells of the stored sweep (`ankle_hip` standing at 0.4, `ppo_walk` walking at 0.6) gave the
   identical 50 per-trial outcomes.
4. **Push fine-tuning broke standing (not fixed).** See the tables: 100 → 40 % unpushed
   standing survival. Likely fixes, not tried: raise the zero-command probability during push
   training, evaluate standing during training, or gate between the two policies on the
   command.

## What I did not get to

- One policy that is both a good stander and a good push-recoverer (see above).
- Whole-body balance: the arms are PD-held; the policy cannot swing them.
- Rough terrain, and pushes during turning or lateral walking (only vx = 0.4 m/s tested).
- Simulation only. Nothing here ran on a real G1.
- `scripts/view.py`'s window needs `mjpython` and a display and was not opened in this session;
  its control loop is checked headless (`--headless N`, also covered by a test).

## Usage

```bash
python3.12 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch  # CPU torch
.venv/bin/pip install -e ".[dev]"
bash scripts/fetch_model.sh   # Menagerie G1 at the pinned commit, into third_party/

# live 3D viewer (macOS needs mjpython); arrows change the command, P pushes, R resets
.venv/bin/mjpython scripts/view.py --controller models/ppo_push --vx 0.4 --push 0.6
.venv/bin/mjpython scripts/view.py --controller models/ppo_walk --auto-push 3
.venv/bin/mjpython scripts/view.py --controller ankle_hip --push 0.4
.venv/bin/python scripts/view.py --controller models/ppo_walk --vx 0.4 --headless 500  # no window

# evaluation
.venv/bin/python scripts/push_sweep.py --trials 50 --controllers ankle_hip,models/ppo_walk,models/ppo_push
.venv/bin/g1-eval --controller models/ppo_walk --command 0.4,0,0 --trials 20
.venv/bin/python scripts/sanity.py models/ppo_walk --episodes 5
.venv/bin/python scripts/make_gif.py --before models/ppo_walk --after models/ppo_push --condition walk --out media/push_walk.gif
.venv/bin/python scripts/make_gif.py --before ankle_hip --after models/ppo_walk --condition stand --out media/push_stand.gif

# training (CPU; resume / fine-tune from a checkpoint with --resume)
.venv/bin/g1-train --out runs/ppo_walk --steps 5750000
.venv/bin/g1-train --out runs/ppo_push --resume models/ppo_walk/final.zip --pushes --steps 7700000
```

Tests (`pytest -q`, ~2 s, no training) cover model loading and the collision setup, the PD
stance, env reset/step, pushes, the gait clock and reference pattern, the air-time reward, PD
gain randomization, deterministic push trials, the GIF episode rule, the viewer's headless
loop and loading both committed policies. CI runs ruff, mypy and pytest on CPU.

## Licence

Code: MIT. The G1 model is © Unitree Robotics, BSD-3-Clause, fetched from MuJoCo Menagerie by
`scripts/fetch_model.sh` and not redistributed here. The policies in `models/` (1.2 MB each)
were trained in this repo.
