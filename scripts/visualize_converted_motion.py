#!/usr/bin/env python3
"""Play a converted G1 motion NPZ directly in MuJoCo, without policy inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("motion", type=Path)
  parser.add_argument(
    "--model",
    type=Path,
    default=Path(__file__).resolve().parents[1]
    / "src/instinct_mj/assets/resources/unitree_g1/xml/g1_29dof_torsobase_popsicle.xml",
  )
  parser.add_argument("--speed", type=float, default=1.0)
  parser.add_argument("--start", type=int, default=0)
  parser.add_argument("--loop", action="store_true")
  args = parser.parse_args()

  raw = np.load(args.motion)
  model = mujoco.MjModel.from_xml_path(str(args.model))
  data = mujoco.MjData(model)
  joint_names = [str(name) for name in raw["joint_names"]]
  joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
  if any(joint_id < 0 for joint_id in joint_ids):
    missing = [name for name, joint_id in zip(joint_names, joint_ids) if joint_id < 0]
    raise ValueError(f"Motion contains joints missing from model: {missing}")

  frame_dt = 1.0 / float(np.asarray(raw["framerate"]).reshape(()))
  frame = max(0, min(args.start, len(raw["joint_pos"]) - 1))

  def write_frame(frame_index: int) -> None:
    data.qpos[:] = 0.0
    data.qpos[:3] = raw["base_pos_w"][frame_index]
    data.qpos[3:7] = raw["base_quat_w"][frame_index]
    for joint_index, joint_id in enumerate(joint_ids):
      data.qpos[model.jnt_qposadr[joint_id]] = raw["joint_pos"][frame_index, joint_index]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      write_frame(frame)
      viewer.sync()
      time.sleep(frame_dt / max(args.speed, 1.0e-3))
      frame += 1
      if frame >= len(raw["joint_pos"]):
        if not args.loop:
          break
        frame = 0


if __name__ == "__main__":
  main()
