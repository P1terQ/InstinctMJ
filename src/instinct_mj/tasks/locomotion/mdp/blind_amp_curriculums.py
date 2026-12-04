from __future__ import annotations

from typing import TypedDict

import torch

from instinct_mj.tasks.locomotion.mdp.blind_amp_terminations import DelayedTerminationManager


class TerrainLevelStage(TypedDict):
  step: int
  max_level: int


def blind_amp_terrain_levels(
  env,
  env_ids: torch.Tensor,
  command_name: str,
  level_stages: list[TerrainLevelStage],
) -> dict[str, torch.Tensor]:
  """Adapt locomotion terrain by performance; randomly reset recovery levels."""
  robot = env.scene["robot"]
  terrain = env.scene.terrain
  terrain_generator = terrain.cfg.terrain_generator
  command = env.command_manager.get_command(command_name)

  distance = torch.norm(
    robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )
  move_up = distance > terrain_generator.size[0] / 2
  move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  move_down &= ~move_up

  recovery = torch.zeros_like(move_up)
  if isinstance(env.termination_manager, DelayedTerminationManager):
    recovery = env.termination_manager._recovery_env_mask[env_ids]
    move_up &= ~recovery
    move_down &= ~recovery

  max_level = 0
  for stage in level_stages:
    if env.common_step_counter >= stage["step"]:
      max_level = stage["max_level"]
  max_level = min(max_level, terrain.max_terrain_level - 1)
  move_up &= terrain.terrain_levels[env_ids] < max_level
  terrain.update_env_origins(env_ids, move_up, move_down)

  recovery_ids = env_ids[recovery]
  if recovery_ids.numel() > 0:
    terrain.terrain_levels[recovery_ids] = torch.randint(
      0, max_level + 1, (recovery_ids.numel(),), device=terrain.terrain_levels.device
    )
  terrain.terrain_levels[env_ids] = torch.clamp(
    terrain.terrain_levels[env_ids], min=0, max=max_level
  )
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]

  levels = terrain.terrain_levels.float()
  result = {
    "mean": levels.mean(),
    "max": levels.max(),
    "cap": torch.tensor(max_level, dtype=torch.float, device=env.device),
  }
  terrain_names = list(terrain_generator.sub_terrains.keys())
  if terrain.terrain_origins.shape[1] == len(terrain_names):
    for terrain_type, name in enumerate(terrain_names):
      mask = terrain.terrain_types == terrain_type
      if mask.any():
        result[name] = levels[mask].mean()
  if isinstance(env.termination_manager, DelayedTerminationManager):
    mask = env.termination_manager._recovery_env_mask
    result["recovery_mean"] = levels[mask].mean()
    result["locomotion_mean"] = levels[~mask].mean()
  return result
