# Whole Body Plane Motion Data Workflow

This note explains how to prepare motion data for
`Instinct-Shadowing-WholeBody-Plane-G1-v0`.

The task uses `MotionReferenceManagerCfg` with `AmassMotionCfg`. For the current
G1 whole-body plane config, the recommended training input is an InstinctMJ
retargeted `.npz` file.

## Target Format

Each retargeted motion file should contain:

```text
framerate      scalar, motion fps
joint_names    list/array[str], names matching the columns of joint_pos
joint_pos      float32 [T, 29], G1 joint positions in radians
base_pos_w     float32 [T, 3], root/base position in world frame
base_quat_w    float32 [T, 4], root/base quaternion in wxyz order
```

The loader then computes joint velocities, base velocities, link poses, and link
velocities internally. `joint_names` does not have to be in MuJoCo order, but it
must contain all G1 simulation joint names so `AmassMotion` can reorder the
columns.

This is different from the original BeyondMimic local tracking files, which
usually contain:

```text
fps
joint_pos
joint_vel
body_pos_w
body_quat_w
body_lin_vel_w
body_ang_vel_w
```

Those files are not directly consumed by the current `WholeBody-Plane`
`AmassMotionCfg`.

## Source Options

### Option A: AMASS or AMASS-Style LAFAN1

Use this route when each source `.npz` has SMPL/AMASS keys:

```text
poses
trans
mocap_framerate or mocap_frame_rate
```

The current project already has the retargeting implementation:

```text
src/instinct_mj/utils/humanoid_ik.py
src/instinct_mj/utils/retarget_smpl_to_joint.py
```

The relevant class is `HumanoidSmplRotationalIK`, which maps SMPL poses to G1
29DoF joint positions and a G1 root pose.

Minimal offline conversion example:

```python
from pathlib import Path

import numpy as np
import torch

from instinct_mj.utils.humanoid_ik import HumanoidSmplRotationalIK
from instinct_mj.utils.retarget_smpl_to_joint import retarget_smpl_to_g1_29dof_joints

ROBOT_URDF = (
    "src/instinct_mj/assets/resources/unitree_g1/urdf/"
    "g1_29dof_torsobase_popsicle.urdf"
)


def convert_amass_file(src: str, dst: str) -> None:
    src_path = Path(src).expanduser().resolve()
    dst_path = Path(dst).expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    raw = np.load(src_path)
    framerate = raw["mocap_framerate"] if "mocap_framerate" in raw else raw["mocap_frame_rate"]
    framerate = float(np.asarray(framerate).item())

    poses = torch.as_tensor(raw["poses"][:, : 24 * 3], dtype=torch.float32).reshape(-1, 24, 3)
    trans = torch.as_tensor(raw["trans"], dtype=torch.float32)

    retarget = HumanoidSmplRotationalIK(
        robot_chain=ROBOT_URDF,
        joint_names=retarget_smpl_to_g1_29dof_joints.joint_names,
        smpl_root_in_robot_link_name="pelvis",
        hip_waist_mixing=0.9,
        translation_scaling=0.75,
        translation_height_offset=0.0,
        device="cpu",
    )

    joint_pos, root_poses = retarget(poses, trans)
    np.savez(
        dst_path,
        framerate=np.asarray(framerate, dtype=np.float32),
        joint_names=np.asarray(retarget.joint_names),
        joint_pos=joint_pos.cpu().numpy().astype(np.float32),
        base_pos_w=root_poses[:, :3].cpu().numpy().astype(np.float32),
        base_quat_w=root_poses[:, 3:].cpu().numpy().astype(np.float32),
    )


convert_amass_file(
    "/path/to/source_motion_poses.npz",
    "/path/to/instinctmj_motions/source_motion_retargeted.npz",
)
```

For a folder, run the same function over the subset you want. Keep the output
filenames ending with `_retargeted.npz` or `_retargetted.npz`; these suffixes
are discovered by `AmassMotion`.

### Option B: GMR Retargeted Pkl

Use this route when you already have GMR output `.pkl` files with:

```text
dof_pos
root_pos
root_rot
fps
```

The project has a converter:

```bash
python -m instinct_mj.scripts.GMR_to_instinct \
  --src /path/to/gmr_pkl_or_folder \
  --tgt /path/to/instinctmj_motions \
  --urdf src/instinct_mj/assets/resources/unitree_g1/urdf/g1_29dof_torsobase_popsicle.urdf \
  --src_frame pelvis \
  --tgt_frame torso_link \
  --num_cpus 8
```

This writes `_retargeted.npz` files in the target folder.

### Option C: LAFAN1 Retargeting Dataset G1 CSV

Use this route when your source files are from `LAFAN1_Retargeting_Dataset/g1`
and each CSV row is:

```text
root_joint(XYZQXQYQZQW), then 29 G1 joint positions
```

Convert one file:

```bash
python -m instinct_mj.scripts.lafan_csv_to_instinct \
  --src ~/robot/humanoid/LAFAN1_Retargeting_Dataset/g1/walk1_subject1.csv \
  --dst ~/robot/humanoid/LAFAN1_Retargeting_Dataset/g1_instinctmj/walk1_subject1_retargeted.npz \
  --overwrite
```

Convert the whole G1 folder:

```bash
python -m instinct_mj.scripts.lafan_csv_to_instinct \
  --src ~/robot/humanoid/LAFAN1_Retargeting_Dataset/g1 \
  --dst ~/robot/humanoid/LAFAN1_Retargeting_Dataset/g1_instinctmj \
  --overwrite
```

The script stores root quaternion as `base_quat_w` in `wxyz` order, because the
LAFAN1 CSV stores root quaternion as `qx qy qz qw`.

### Option D: Raw LAFAN1 BVH

The current repository does not include a direct BVH-to-G1 retargeting pipeline.
For raw LAFAN1 BVH, first convert it with an external SMPL/GMR retargeting
pipeline, then use Option A or Option B:

```text
LAFAN1 BVH -> AMASS/SMPL-style poses.npz -> Option A
LAFAN1 BVH -> GMR pkl                  -> Option B
```

## Connect Data to WholeBody-Plane

Edit:

```text
src/instinct_mj/tasks/shadowing/whole_body/config/g1/plane_shadowing_cfg.py
```

Set the active motion block:

```python
MOTION_NAME = "WaveDance"
_hacked_selected_files_ = [
    "wave_retargeted.npz",
    "dance_retargeted.npz",
]
```

Then set the `AmassMotionCfgBase` path to the folder containing those files:

```python
path=os.path.expanduser("/path/to/instinctmj_motions"),
retargetting_func=None,
filtered_motion_selection_filepath=f"/tmp/{MOTION_NAME}.yaml",
```

Keep `_hacked_selected_files_` relative to `path`.

## Quick Sanity Check

Check one output file:

```bash
python - <<'PY'
import numpy as np

p = "/path/to/instinctmj_motions/wave_retargeted.npz"
d = np.load(p, allow_pickle=True)
print(d.files)
for k in ["framerate", "joint_names", "joint_pos", "base_pos_w", "base_quat_w"]:
    print(k, d[k].shape, d[k].dtype)
PY
```

Expected shape pattern:

```text
framerate ()
joint_names (29,)
joint_pos (T, 29)
base_pos_w (T, 3)
base_quat_w (T, 4)
```

Then run a small training smoke test:

```bash
python -m instinct_mj.scripts.instinct_rl.train \
  Instinct-Shadowing-WholeBody-Plane-G1-v0 \
  --num-envs 128 \
  --device cuda:0 \
  --agent.max_iterations 10 \
  --agent.run_name smoke
```

## Practical Notes

- For standing wave motions, start with one short, stable clip before mixing
  multiple files.
- For dance motions, avoid clips with large jumps, deep crouches, long airborne
  intervals, or severe root drift until the basic pipeline works.
- `translation_scaling` and `translation_height_offset` in
  `HumanoidSmplRotationalIK` strongly affect foot height and root motion. Keep
  the documented defaults first, then tune only if replay/training shows clear
  ground penetration or floating.
- The real-robot deployment order must match the InstinctMJ G1 MuJoCo joint
  order after the loader reorders the motion.
