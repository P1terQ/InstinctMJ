from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from mjlab.managers import SceneEntityCfg

from instinct_mj.tasks.locomotion.mdp.blind_amp_terminations import DelayedTerminationManager


class _MotionResetCache:
  def __init__(self) -> None:
    self._frames: dict[str, dict[str, torch.Tensor]] = {}

  def load(self, directory: str, device: str) -> dict[str, torch.Tensor]:
    directory = os.path.abspath(os.path.expanduser(directory))
    if directory not in self._frames:
      keys = ("base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w", "joint_pos", "joint_vel")
      clips: list[dict[str, torch.Tensor]] = []
      for path in sorted(Path(directory).glob("*.npz")):
        raw = np.load(path)
        missing = set(keys) - set(raw.files)
        if missing:
          raise ValueError(f"{path} lacks {sorted(missing)}; regenerate converted AMP motions")
        clips.append({key: torch.as_tensor(raw[key], device=device) for key in keys})
      if not clips:
        raise ValueError(f"No converted AMP clips found in {directory}")
      self._frames[directory] = {
        key: torch.cat([clip[key] for clip in clips], dim=0) for key in keys
      }
    return self._frames[directory]


_MOTION_CACHE = _MotionResetCache()


def setup_blind_amp_recovery(
  env,
  env_ids: torch.Tensor | None,
  recovery_buffer_name: str = "recovery",
  recovery_env_ratio: float = 0.4,
  max_delay_steps: int = 250,
  command_name: str = "base_velocity",
  terrain_names: Sequence[str] | None = None,
  immediate_termination_names: Sequence[str] = ("nan_detection",),
) -> None:
  """Install the original AMP random delayed-reset recovery subset."""
  del env_ids, recovery_buffer_name
  recovery_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  eligible_ids = torch.arange(env.num_envs, device=env.device)
  if terrain_names is not None:
    command_term = env.command_manager.get_term(command_name)
    eligible = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for terrain_name in terrain_names:
      if terrain_name not in command_term.terrain_name_indices:
        raise ValueError(f"Recovery terrain `{terrain_name}` is not registered in the command term.")
      eligible |= command_term.terrain_name_indices[terrain_name]
    eligible_ids = torch.where(eligible)[0]
  recovery_count = min(int(recovery_env_ratio * env.num_envs), eligible_ids.numel())
  if recovery_count > 0:
    recovery_mask[eligible_ids[torch.randperm(eligible_ids.numel(), device=env.device)[:recovery_count]]] = True
  env.termination_manager = DelayedTerminationManager(
    base=env.termination_manager,
    recovery_env_mask=recovery_mask,
    max_delay_steps=max_delay_steps,
    immediate_termination_names=tuple(immediate_termination_names),
  )


def reset_robot_from_motion_data(
  env,
  env_ids: torch.Tensor,
  motion_dir: str,
  recovery_dir: str,
  recovery_only: bool = False,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Reset normal envs from walk clips and delayed envs from recovery clips."""
  robot = env.scene[asset_cfg.name]
  recovery_mask = env.termination_manager._recovery_env_mask[env_ids]
  reset_groups = (
    ((env_ids[recovery_mask], recovery_dir),)
    if recovery_only
    else ((env_ids[~recovery_mask], motion_dir), (env_ids[recovery_mask], recovery_dir))
  )
  for selected_ids, directory in reset_groups:
    if selected_ids.numel() == 0:
      continue
    frames = _MOTION_CACHE.load(directory, str(env.device))
    frame_ids = torch.randint(
      frames["joint_pos"].shape[0], (selected_ids.numel(),), device=env.device
    )
    state = {key: value[frame_ids] for key, value in frames.items()}
    root_pos = state["base_pos_w"].clone()
    root_pos[:, :2] = env.scene.env_origins[selected_ids, :2]
    root_pos[:, 2] += env.scene.env_origins[selected_ids, 2]
    robot.write_root_link_pose_to_sim(
      torch.cat((root_pos, state["base_quat_w"]), dim=-1), env_ids=selected_ids
    )
    robot.write_root_link_velocity_to_sim(
      torch.cat((state["base_lin_vel_w"], state["base_ang_vel_w"]), dim=-1), env_ids=selected_ids
    )
    limits = robot.data.soft_joint_pos_limits[selected_ids]
    joint_pos = state["joint_pos"].clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(joint_pos, state["joint_vel"], env_ids=selected_ids)
