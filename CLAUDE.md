# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

InstinctMJ is the **mjlab-native port of InstinctLab** — the environment side of [Project-Instinct](https://project-instinct.github.io/) for humanoid whole-body control RL. It runs on **MuJoCo Warp** (GPU-accelerated physics) via `mjlab` and integrates with `instinct_rl` for PPO training.

**Robot platform:** Unitree G1 (29-DoF, torso-base popsicle model). Joint order follows the **MuJoCo/MJCF native order** — NOT IsaacLab's order. Checkpoint weights are not cross-compatible with IsaacLab-trained policies.

## Build & Development Commands

```bash
# Install (requires mjlab already in the environment)
pip install -e src/instinct-rl
pip install -e .

# Lint / format (pre-commit: black line-length=120, isort, pyupgrade --py310-plus, codespell)
python -m instinct_mj.scripts.format_code          # all files
python -m instinct_mj.scripts.format_code <file>   # specific files
pre-commit run --all-files                          # direct pre-commit

# List registered tasks
python -m instinct_mj.scripts.list_envs
python -m instinct_mj.scripts.list_envs shadowing   # filter by keyword

# Train
python -m instinct_mj.scripts.instinct_rl.train Instinct-Locomotion-Flat-G1-v0
python -m instinct_mj.scripts.instinct_rl.train <task-id> --num_envs 2048 --device cuda:0

# Play (requires --load-run)
python -m instinct_mj.scripts.instinct_rl.play Instinct-Locomotion-Flat-G1-Play-v0 --load-run <run_name>

# Dot-override any config value from CLI
python -m instinct_mj.scripts.instinct_rl.train <task-id> --agent.max_iterations=10000
```

There is no test suite. Validation is done by running training/playback.

## Architecture

### Package layout (`src/instinct_mj/`)

| Module | Purpose |
|---|---|
| `tasks/` | Task definitions organized by family, each with colocated env + RL configs |
| `tasks/registry.py` | Central registry: `register_instinct_task()` binds task-id → env cfg + RL cfg |
| `envs/` | `InstinctRlEnv` (extends mjlab `ManagerBasedRlEnv`), `InstinctScene`, env cfg base |
| `envs/mdp/` | MDP component overrides: actions, commands, curriculums, events, observations, rewards, terminations |
| `managers/` | `MultiRewardManager` — groups reward terms for multi-objective RL; `MultiRewardCfg` |
| `rl/` | Instinct-RL config dataclasses: `InstinctRlOnPolicyRunnerCfg`, PPO algo, ActorCritic variants (Recurrent, MoE, VAE, Encoder, Estimator) |
| `assets/` | Unitree G1 MJCF/XML robot definitions, actuator configs, motor specs |
| `terrains/` | Terrain generators: height-field, trimesh, virtual obstacles |
| `sensors/` | Custom sensors: volume points, grouped ray caster, noisy camera variants |
| `motion_reference/` | Motion data loading, buffering, and management for tracking/shadowing tasks |
| `monitors/` | Auxiliary stat logging during rollouts |
| `scripts/` | CLI entry points: train, play, list_envs, format_code, ONNX export, data pipeline tools |
| `utils/` | Humanoid IK/FK, motion validation, SMPL retargeting, Perlin noise, Warp helpers |

### Task registration pattern

Each task family is auto-discovered via `instinct_mj.tasks.__init__` importing sub-packages. A task registers itself with:

```python
register_instinct_task(
    task_id="Instinct-MyTask-v0",
    env_cfg_factory=lambda: build_env_cfg(play=False),
    play_env_cfg_factory=lambda: build_env_cfg(play=True),
    instinct_rl_cfg_factory=my_rl_cfg,
)
```

Every train task should have a matching `-Play-v0` variant. Config is built by factory functions (not dataclass instances directly) so overrides apply cleanly.

### Env config structure (mjlab manager-based pattern)

Env configs (`InstinctLabRLEnvCfg` extending `ManagerBasedRlEnvCfg`) organize MDP components as dictionary-style configs:

- `scene` — `SceneCfg` with MuJoCo asset entity (NOT USD/prim_path)
- `actions` — dict of action cfg (e.g., `JointPositionActionCfg`)
- `observations` — dict of `ObservationGroupCfg` containing `ObservationTermCfg`
- `rewards` — dict of reward groups, each containing `RewardTermCfg` terms; groups use `MultiRewardCfg` subclasses
- `commands` — dict of command generators
- `terminations` — dict of `TerminationTermCfg`
- `events` — dict of `EventTermCfg` for domain randomization
- `curriculum` — dict of `CurriculumTermCfg`
- `monitors` — monitor configs (InstinctMJ extension)

### Key differences from InstinctLab (Isaac Sim)

- Robot loaded from **MJCF/XML**, not USD. Use `EntityCfg(spec_fn=...)` with `mujoco.MjSpec`.
- Joint order is MuJoCo-native — policy weights are NOT cross-compatible with IsaacLab.
- No `@configclass` decorator; configs are plain `@dataclass` with dict-based manager configs.
- Terrain uses mjlab's entity system; custom importers honor `cfg.class_type`.
- `MultiRewardManager` wraps grouped reward terms with episode-level logging matching InstinctLab conventions.

### RL config hierarchy

`InstinctRlOnPolicyRunnerCfg` contains:
- `policy: InstinctRlActorCriticCfg` — network architecture (class_name resolves to implementation at runtime)
- `algorithm: InstinctRlPpoAlgorithmCfg` — PPO hyperparameters, distillation, discriminator (AMP)
- `normalizers: dict[str, InstinctRlNormalizerCfg]` — observation normalization

Compound policy variants (set `class_name` to activate): `ActorCriticRecurrent`, `MoEActorCritic`, `VaeActorCritic`, `EncoderActorCritic`, `EstimatorActorCritic`, and combinations thereof.

## Migration Rules (from AGENTS.md)

When modifying this codebase:
- **Do not modify `instinct_rl` or `mjlab`** unless explicitly asked. Those repos are reference-only.
- **One-to-one function mapping** from the InstinctLab original — do not add helper/wrapper functions or compress steps for "elegance."
- **No compat/adaptor layers.** Convert directly to mjlab-native APIs.
- **Rewards must use mjlab `RewardTermCfg`** expression; other managers follow mjlab dict-based config patterns.
- **Keep InstinctLab naming conventions** (e.g., `hack_generator`) — only rename where mjlab field mapping absolutely requires it.
- **Clean up old-framework residue** (imports, types, comments, paths).
- Scale/damping/effort values in `assets/unitree_g1.py` are physical motor specs — do not tune without explicit request.
