# Native AMP blind teacher + shoe depth teacher student

Task: `Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0`.

Both checkpoints are relative to the repository root:

- Blind: `logs/instinct_rl/g1_blind_amp_rough_no_shoe/2026-10-06_22-41-19_amp-aligned-v2/model_42500.pt`.
- Depth: `logs/instinct_rl/g1_parkour_shoe_edge_curriculum/2026-11-07_15-30-29_11-7-stumblevolume-tuneslope/model_28000.pt`.

The student uses the shoe robot. The blind teacher was trained without shoes;
copying its actor preserves its action mapping, not its closed-loop behavior
under the different foot geometry.

## Architecture and observation contract

The actor uses a four-frame, time-major `amp_proprio` term. Each frame has 96
values in the original AMP order: IMU angular velocity, pelvis-frame gravity,
velocity command, relative joint positions, relative joint velocities, and last
actions. Values are unscaled, with the original per-component observation noise.
The 384-value history uses the blind checkpoint's frozen policy normalization.

The depth branch copies the depth teacher's CNN and depth normalization. The
student concatenates the 384 normalized native AMP inputs with the 128 CNN
features, followed by an MLP with hidden sizes 512/256/128. All blind actor
weights and exploration standard deviations are copied. The extra visual
columns in the first layer start at zero, so initial actions match the blind
actor. Those columns update immediately; encoder gradients become nonzero once
the actor assigns weight to visual features.

The existing eight-frame depth-teacher observation terms remain available for
teacher queries. They are excluded from the student's actor proprio input.
Teacher queries select exactly that teacher's inputs and apply its normalizer.
The critic uses the existing hybrid critic observations and a 512/256/128 MLP;
it starts from random weights because the blind critic's privileged inputs do
not match the student. Its depth encoder is transferred from the depth teacher.

The student keeps the blind teacher's native action scale/default joint offsets.
Depth teacher previous-action histories are converted from student units to
depth teacher units before querying. Depth labels and teacher-executed actions
are converted back to student units, preserving physical joint position targets.

## Training

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0 \
  --device cuda:0 \
  --num-envs 2048 \
  --agent.run_name native-amp42500-depth28000 \
  --agent.max_iterations 20000
```

This starts a new student initialized from the blind actor; do not pass
`--agent.resume True` with a teacher checkpoint. Resume applies only to an
existing checkpoint of this new student task.

The task inherits the existing hybrid terrain/recovery setup, PPO plus dual
action distillation, 25% depth-teacher parkour episodes, temporal loss coefficient
0.1 and horizon 4, and rough command curriculum from iterations 10k to 20k.
DAgger replay is disabled. No additional AMP loss or new training stages are
introduced. Existing student tasks retain their original architectures and
teacher settings.

### Parkour terrain alignment (2026-11-12)

The native AMP shoe task now copies parkour terrain configs and target sampling
from `instinct_g1_parkour_amp_shoe_edge_curriculum_cfg`. The two rough terrains
keep their existing geometry, 20%/10% proportions, random velocity commands,
recovery resets, and 10k-to-20k command curriculum. The depth teacher's parkour
proportions are scaled together from 90% to 70%:

| Parkour terrain | Configured share of all terrain |
| --- | ---: |
| Gap | 7.78% |
| Ascending stairs | 11.67% |
| Ascending high steps | 3.89% |
| Descending stairs | 11.67% |
| Descending high steps | 3.89% |
| Boxes | 7.78% |
| Inverted slope | 7.78% |
| Single platform step | 7.78% |
| Non-inverted slope | 7.78% |

Both slopes have a 25-degree maximum grade and 0.015 m Perlin noise; boxes and
the single platform step include the teacher's small surface/ground pitch
randomization. Terrain columns discretize these shares; the default 20 columns
include every terrain and allocate exactly six columns to rough. Both newly
included terrains use depth supervision and depth-teacher episode sampling.

Existing student checkpoints remain loadable. Resuming uses the updated terrain
distribution and preserves the saved optimizer and curriculum iteration. Use a
new run name to distinguish this setting from the original terrain mixture.
This alignment changes terrain/target sampling only; reward settings retain
the existing hybrid definition.

## Play

```bash
python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0 \
  --checkpoint-file logs/instinct_rl/g1_parkour_hybrid_student_native_amp_shoe/<run>/model_20000.pt \
  --viewer native --device cuda:0 --num-envs 32
```

## Validation

Run focused regression tests:

```bash
python -m unittest discover -s tests -p test_native_amp_hybrid_student.py
python -m unittest discover -s tests -p 'test_hybrid*.py'
```

The GPU smoke test with the actual requested checkpoints is recorded under
`logs/evaluation/native_amp_student_smoke_20261111/`. It checks native input and
initial action matching, depth action conversion, checkpoint reload, and three
PPO/distillation iterations with nonzero actor and depth encoder updates. It is
an implementation check, not evidence of a converged student.
