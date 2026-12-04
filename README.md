# InstinctMJ

## 整理版说明

GitHub 仓库：[P1terQ/InstinctMJ](https://github.com/P1terQ/InstinctMJ)

本目录来自官方提交 `6801c5a`，仅保留官方代码、配置和官方 README。没有加入本地后期的 `no_shoe_sim2real` 训练改动、实验日志或私有导出模型。官方 Parkour 权重请使用本文下方提供的 Google Drive 链接下载。

[![mjlab](https://img.shields.io/badge/framework-mjlab-4C7AF2.svg)](https://github.com/mujocolab/mjlab)
[![MuJoCo Warp](https://img.shields.io/badge/simulator-MuJoCo%20Warp-silver.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://docs.python.org/3/)
[![Platform](https://img.shields.io/badge/platform-linux--x86__64-orange.svg)](https://releases.ubuntu.com/)
[![instinct_rl](https://img.shields.io/badge/training-instinct__rl-brightgreen.svg)](https://github.com/project-instinct/instinct_rl)

## Overview

This repository is the `mjlab-native port` of [InstinctLab](https://github.com/project-instinct/InstinctLab), serving as the environment side of [Project-Instinct](https://project-instinct.github.io/).

We aim to industrialize Reinforcement Learning for humanoid whole-body control, with task families implemented on top of `mjlab` and integrated into the Project-Instinct training workflow.

**Key Features:**

- `Standalone package` Work outside the core `mjlab` repository while keeping task development self-contained.
- `Task suite` Provide locomotion, shadowing, perceptive, and parkour task families for humanoid control on `mjlab`.
- `Unified ecosystem` Integrate directly with [instinct_rl](https://github.com/project-instinct/instinct_rl) for train / play / export workflows.
- `Structured outputs` Keep experiment logs under `logs/instinct_rl/<experiment_name>/<timestamp_run>/` to match the Project-Instinct workflow.

**Keywords:** mjlab, mujoco-warp, instinct_rl, humanoid

## Warning

This codebase is under [CC BY-NC 4.0 license](LICENSE). You may not use the material for commercial purposes, for example to advertise commercial products or redistribute the code as part of a commercial offering.

## Attention

Do not directly use checkpoints trained outside `InstinctMJ` with `InstinctMJ`.

- `InstinctMJ` loads the robot from XML / MJCF, and the resulting joint order is not the same as the joint order used in IsaacLab.
- Policy inputs / outputs tied to joint ordering are therefore not directly checkpoint-compatible across different simulator setups.
- Please release and use weights trained in `InstinctMJ` for `InstinctMJ` tasks.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CONTRIBUTOR_AGREEMENT.md](CONTRIBUTOR_AGREEMENT.md) for contribution requirements.

## Installation

This README uses a plain Python / pip workflow. Activate the Python environment
that already contains your pip-installed `mjlab`, then run commands from the
`InstinctMJ` directory:

```bash
python -m pip install --upgrade pip setuptools wheel

# If mjlab is not already installed in this environment:
python -m pip install "mjlab==1.4.0"

# Install the training backend bundled with this checkout.
python -m pip install -e src/instinct-rl

# Install InstinctMJ itself.
python -m pip install -e .

python -m instinct_mj.scripts.list_envs
```

If you want to keep an existing `mjlab` / MuJoCo stack untouched, install
`InstinctMJ` without dependency resolution after the required packages are
already present:

```bash
python -m pip install -e . --no-deps
```

Prerequisites:

- Python `3.10` to `3.13` (`requires-python = ">=3.10,<3.14"`).
- Linux x86_64 or macOS arm64.
- `mjlab` must be installed in the active Python environment, for example with
  `python -m pip install "mjlab==1.4.0"`.
- `instinct_rl` must be installed before `InstinctMJ`; the bundled checkout
  under `src/instinct-rl` works with
  `python -m pip install -e src/instinct-rl`.

After installation, run training and playback through Python module entry
points so the active interpreter is always used:

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Locomotion-Flat-G1-v0
python -m instinct_mj.scripts.instinct_rl.play Instinct-Locomotion-Flat-G1-Play-v0 --load-run <run_name>
```

## Set up IDE (Optional)

If VSCode / Pylance misses local imports in a multi-repository workspace, add these paths to `.vscode/settings.json`:

```json
{
  "python.analysis.extraPaths": [
    "<workspace_dir>/InstinctMJ/src",
    "<workspace_dir>/InstinctMJ/src/instinct-rl"
  ]
}
```

## Task Suite

Registered task IDs:

- `Instinct-Locomotion-Flat-G1-v0`
- `Instinct-Locomotion-Flat-G1-Play-v0`
- `Instinct-BeyondMimic-Plane-G1-v0`
- `Instinct-BeyondMimic-Plane-G1-Play-v0`
- `Instinct-Shadowing-WholeBody-Plane-G1-v0`
- `Instinct-Shadowing-WholeBody-Plane-G1-Play-v0`
- `Instinct-Perceptive-Shadowing-G1-v0`
- `Instinct-Perceptive-Shadowing-G1-Play-v0`
- `Instinct-Perceptive-Shadowing-G1-OneMotion-v0`
- `Instinct-Perceptive-Shadowing-G1-OneMotion-Play-v0`
- `Instinct-Perceptive-HOI-Shadowing-G1-v0`
- `Instinct-Perceptive-HOI-Shadowing-G1-Play-v0`
- `Instinct-Perceptive-Vae-G1-v0`
- `Instinct-Perceptive-Vae-G1-Play-v0`
- `Instinct-Parkour-Target-Amp-G1-v0`
- `Instinct-Parkour-Target-Amp-G1-Play-v0`

Use the CLI to inspect the full list at any time:

```bash
python -m instinct_mj.scripts.list_envs
python -m instinct_mj.scripts.list_envs shadowing
```

## Quick Start

Train:

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Locomotion-Flat-G1-v0
python -m instinct_mj.scripts.instinct_rl.train Instinct-Perceptive-Shadowing-G1-v0
```

Play (`--load-run` is required):

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Locomotion-Flat-G1-Play-v0 --load-run <run_name>
python -m instinct_mj.scripts.instinct_rl.play Instinct-Perceptive-Shadowing-G1-Play-v0 --load-run <run_name>
```

Play perceptive shadowing with released weights:

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Perceptive-Shadowing-G1-Play-v0 \
  --load-run <downloaded_run_dir> \
  --checkpoint-file <checkpoint_file>
```

Pretrained weights:

- Google Drive: [Pretrained weights](https://drive.google.com/drive/folders/1RPjbZjurknhlvlj9dxAUkARkcEyexQvF?usp=sharing)

Export ONNX for parkour:

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --export-onnx
```

Play parkour with released weights:

```bash
python -m instinct_mj.scripts.instinct_rl.play Instinct-Parkour-Target-Amp-G1-Play-v0 \
  --load-run <downloaded_run_dir> \
  --checkpoint-file <checkpoint_file>
```

Parkour pretrained weights:

- Google Drive: [Parkour pretrained weights](https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE?usp=drive_link)

Before training or playing parkour tasks, update the local dataset root in
`src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py`:

```python
_PARKOUR_DATASET_DIR = os.path.expanduser("~/your/path/to/parkour_motion_reference")
```

If your filtered motion list is stored elsewhere, also update
`filtered_motion_selection_filepath` in the same file. See
`src/instinct_mj/tasks/parkour/README.md` for task-specific notes, including
G1 parkour debug commands such as `--debug-depth-image True`,
`--debug-terrain-scan-vis True`, `--debug-foot-scan-vis True`, and
`--debug-virtual-edge-vis True`.

Useful Python module entry points:

```bash
python -m instinct_mj.scripts.instinct_rl.train Instinct-Locomotion-Flat-G1-v0
python -m instinct_mj.scripts.instinct_rl.play Instinct-Locomotion-Flat-G1-Play-v0 --load-run <run_name>
python -m instinct_mj.scripts.list_envs
python -m instinct_mj.scripts.format_code
```

## Code Formatting

We use `pre-commit` for formatting and hygiene checks.

Install `pre-commit`:

```bash
python -m pip install pre-commit
```

Run all checks:

```bash
python -m pre_commit run --all-files
```

Or use the local helper command:

```bash
python -m instinct_mj.scripts.format_code
```

To enable hooks on every commit:

```bash
python -m pre_commit install
```

## Train Your Own Projects

To preserve your own experiments and logs, it is usually better to create your own task package or repository and reuse the task patterns from `InstinctMJ`.

If you want to add a new task directly in this repository:

- Create a new folder under `src/instinct_mj/tasks/<your_project>/`.
- Add `__init__.py` at each package level.
- Register tasks with `register_instinct_task()`.
- Keep the environment config and `instinct_rl` config colocated in the task package.

Example registration pattern:

```python
from instinct_mj.tasks.registry import register_instinct_task

from .my_env_cfg import MyEnvCfg, MyEnvCfg_PLAY
from .rl_cfgs import my_instinct_rl_cfg

register_instinct_task(
    task_id="Instinct-My-Task-v0",
    env_cfg_factory=MyEnvCfg,
    play_env_cfg_factory=MyEnvCfg_PLAY,
    instinct_rl_cfg_factory=my_instinct_rl_cfg,
)
```

## 中文快速入口

本仓库用于 G1 depth parkour 训练。当前整理版保留基础 G1 Parkour、NoShoe、EdgeCurriculum、Ablate、StepRobust 和相关 hybrid/motion-shadowing 配置，不包含四足任务或已移除的 G1 belief/terrain-scan 任务。

自训练 checkpoint：`checkpoints/g1_parkour_no_shoe_edge_curriculum_model_52000.pt`。该文件通过 Git LFS 管理，官方 Parkour 权重仍见本文的官方下载链接。
