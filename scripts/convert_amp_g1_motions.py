#!/usr/bin/env python3
"""Convert AMP_mjlab G1 clips into InstinctMJ no-shoe retargeted NPZ files."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


SOURCE_JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def _joint_names(model: mujoco.MjModel) -> list[str]:
  return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]


def _quat_inverse(q: np.ndarray) -> np.ndarray:
  return np.asarray((q[0], -q[1], -q[2], -q[3]), dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  out = np.empty(4, dtype=np.float64)
  mujoco.mju_mulQuat(out, a, b)
  return out


def convert_file(source: Path, destination: Path, source_xml: Path, target_xml: Path) -> None:
  source_model = mujoco.MjModel.from_xml_path(str(source_xml))
  target_model = mujoco.MjModel.from_xml_path(str(target_xml))
  target_data = mujoco.MjData(target_model)
  target_joint_names = _joint_names(target_model)
  reorder = [SOURCE_JOINT_NAMES.index(name) for name in target_joint_names]
  source_body_names = [mujoco.mj_id2name(source_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, source_model.nbody)]
  target_body_names = [mujoco.mj_id2name(target_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, target_model.nbody)]
  # Some target-only sensor/visual bodies have no entry in AMP data. Keep the
  # physical intersection; AMP body names select the required subset by name.
  target_body_names = [name for name in target_body_names if name in source_body_names]
  body_reorder = [source_body_names.index(name) for name in target_body_names]
  source_torso_id = mujoco.mj_name2id(source_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
  target_torso_id = mujoco.mj_name2id(target_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
  source_pelvis_id = mujoco.mj_name2id(source_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  target_pelvis_id = mujoco.mj_name2id(target_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  waist_names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
  waist_qadr = [target_model.jnt_qposadr[mujoco.mj_name2id(target_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in waist_names]
  if source_torso_id < 0 or target_torso_id < 0:
    raise ValueError("Both source and target models must contain torso_link")

  raw = np.load(source)
  joint_pos = np.asarray(raw["joint_pos"], dtype=np.float64)
  converted_joint_pos = joint_pos[:, reorder].copy()
  base_pos_w = np.empty((joint_pos.shape[0], 3), dtype=np.float32)
  base_quat_w = np.empty((joint_pos.shape[0], 4), dtype=np.float32)
  for frame in range(joint_pos.shape[0]):
    target_data.qpos[7:] = converted_joint_pos[frame]
    target_data.qpos[:3] = 0.0
    target_data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(target_model, target_data)
    # The target model is torso-base, so its free root must match the source
    # torso pose. Aligning it to source pelvis produces visibly incorrect arms.
    base_pos_w[frame] = raw["body_pos_w"][frame, source_torso_id - 1]
    base_quat_w[frame] = raw["body_quat_w"][frame, source_torso_id - 1]

    source_torso_pos = raw["body_pos_w"][frame, source_torso_id - 1]
    source_torso_quat = raw["body_quat_w"][frame, source_torso_id - 1]
    source_pelvis_pos = raw["body_pos_w"][frame, source_pelvis_id - 1]
    source_pelvis_quat = raw["body_quat_w"][frame, source_pelvis_id - 1]
    target_pelvis_pos_b = np.empty(3)
    mujoco.mju_rotVecQuat(target_pelvis_pos_b, source_pelvis_pos - source_torso_pos, _quat_inverse(source_torso_quat))
    target_pelvis_quat_b = _quat_mul(_quat_inverse(source_torso_quat), source_pelvis_quat)

    def pelvis_residual(waist_q: np.ndarray) -> np.ndarray:
      target_data.qpos[waist_qadr] = waist_q
      mujoco.mj_forward(target_model, target_data)
      pos = target_data.xpos[target_pelvis_id]
      quat = target_data.xquat[target_pelvis_id]
      quat_err = _quat_mul(_quat_inverse(target_pelvis_quat_b), quat)
      return np.concatenate((pos - target_pelvis_pos_b, 0.2 * quat_err[1:]))

    initial_waist = target_data.qpos[waist_qadr].copy()
    solved = least_squares(pelvis_residual, initial_waist, max_nfev=20, xtol=1e-8, ftol=1e-8, gtol=1e-8)
    target_data.qpos[waist_qadr] = solved.x
    converted_joint_pos[frame, [target_joint_names.index(name) for name in waist_names]] = solved.x
    target_data.qpos[:3] = base_pos_w[frame]
    target_data.qpos[3:7] = base_quat_w[frame]
    mujoco.mj_forward(target_model, target_data)
    if not np.allclose(target_data.xpos[target_torso_id], base_pos_w[frame], atol=2.0e-4):
      raise ValueError(f"Torso FK mismatch in {source.name}, frame {frame}")

  fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
  converted_joint_vel = np.asarray(raw["joint_vel"], dtype=np.float64)[:, reorder].copy()
  waist_indices = [target_joint_names.index(name) for name in waist_names]
  converted_joint_vel[:, waist_indices] = np.gradient(converted_joint_pos[:, waist_indices], axis=0) * fps
  # Link states are physical quantities and do not depend on which link owns
  # the free joint. Preserve source values and only reorder the body axis.
  body_pos_w = np.asarray(raw["body_pos_w"], dtype=np.float32)[:, body_reorder]
  body_quat_w = np.asarray(raw["body_quat_w"], dtype=np.float32)[:, body_reorder]
  body_lin_vel_w = np.asarray(raw["body_lin_vel_w"], dtype=np.float32)[:, body_reorder]
  body_ang_vel_w = np.asarray(raw["body_ang_vel_w"], dtype=np.float32)[:, body_reorder]
  torso_idx = target_body_names.index("torso_link")

  destination.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    destination,
    fps=np.asarray(fps, dtype=np.float64).reshape(1),
    framerate=np.asarray(fps, dtype=np.float64).reshape(()),
    joint_names=np.asarray(target_joint_names),
    body_names=np.asarray(target_body_names),
    joint_pos=converted_joint_pos.astype(np.float32),
    joint_vel=converted_joint_vel.astype(np.float32),
    base_pos_w=base_pos_w,
    base_quat_w=base_quat_w,
    base_lin_vel_w=body_lin_vel_w[:, torso_idx],
    base_ang_vel_w=body_ang_vel_w[:, torso_idx],
    body_pos_w=body_pos_w,
    body_quat_w=body_quat_w,
    body_lin_vel_w=body_lin_vel_w,
    body_ang_vel_w=body_ang_vel_w,
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("source", type=Path, help="AMP_mjlab g1/amp directory")
  parser.add_argument("destination", type=Path, help="InstinctMJ blind_amp directory")
  parser.add_argument("--source-xml", type=Path, required=True)
  parser.add_argument("--target-xml", type=Path, required=True)
  args = parser.parse_args()
  for split in ("WalkandRun", "Recovery"):
    for source in sorted((args.source / split).glob("*.npz")):
      destination = args.destination / split / f"{source.stem}_retargeted.npz"
      convert_file(source, destination, args.source_xml, args.target_xml)
      print(destination)


if __name__ == "__main__":
  main()
