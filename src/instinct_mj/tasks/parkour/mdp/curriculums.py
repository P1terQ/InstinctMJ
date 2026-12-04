from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg

from instinct_mj.terrains import TerrainImporter

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

    from .commands import PoseVelocityCommand


def terrain_levels_route_success(
    env: ManagerBasedRlEnv,
    env_ids: Sequence[int],
    command_name: str,
) -> torch.Tensor:
    """Update terrain difficulty only from completed route outcomes."""
    terrain: TerrainImporter = env.scene.terrain
    command: PoseVelocityCommand = env.command_manager.get_term(command_name)
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    neutral = (
        command.is_standing_env[env_ids]
        | command.random_velocity_indices[env_ids]
        | (env.episode_length_buf[env_ids] == 0)
    )
    move_up = command.goal_success[env_ids] & ~neutral
    move_down = ~command.goal_success[env_ids] & ~neutral
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def tracking_exp_vel(
    env: ManagerBasedRlEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: tuple = (0.3, 0.6),
    ang_vel_threshold: tuple = (0.3, 0.5),
) -> torch.Tensor:
    """Curriculum based on the velocity tracking performance (exponential score) of the robot.

    This term is used to increase the difficulty of the terrain when the robot tracks its commanded velocity well
    (high score). It decreases the difficulty when the robot tracks its commanded velocity poorly (low score).

    Args:
        env: The learning environment.
        env_ids: The environment ids for which the curriculum should be computed.
        asset_cfg: The configuration of the robot articulation in the scene.
        lin_vel_threshold: A tuple specifying the lower and upper threshold for the linear velocity tracking
            score (exponential kernel).
            If the score is below the lower threshold (poor tracking), the terrain difficulty is decreased.
            If the score is above the upper threshold (good tracking), the terrain difficulty is increased.
        ang_vel_threshold: A tuple specifying the lower and upper threshold for the angular velocity tracking
            score (exponential kernel).
            Similar logic applies as lin_vel_threshold.
    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Entity = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    tracking_exp_vel_xy = command.metrics["tracking_exp_vel_xy"][env_ids]
    tracking_exp_vel_yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]
    move_up = (tracking_exp_vel_xy > lin_vel_threshold[1]) * (tracking_exp_vel_yaw > ang_vel_threshold[1])
    move_down = tracking_exp_vel_xy < lin_vel_threshold[0]
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


def terrain_scan_noise_alpha(
    env: ManagerBasedRlEnv,
    env_ids: Sequence[int],
    observation_group: str = "policy",
    observation_term: str = "height_scan",
    start_level: int = 2,
    end_level: int = 6,
) -> dict[str, torch.Tensor]:
    """Update terrain-scan noise alpha from the current terrain curriculum level."""
    del env_ids
    terrain: TerrainImporter = env.scene.terrain
    terrain_levels = terrain.terrain_levels.float()
    terrain_level_mean = torch.mean(terrain_levels)
    denom = max(float(end_level - start_level), 1.0e-6)
    alpha = torch.clamp((terrain_level_mean - float(start_level)) / denom, 0.0, 1.0)
    term = env.observation_manager.get_term_cfg(observation_group, observation_term).func
    if not hasattr(term, "set_noise_alpha"):
        raise TypeError(
            f"Observation term {observation_group}/{observation_term} does not support scan noise curriculum."
        )
    term.set_noise_alpha(alpha)
    return {
        "alpha": alpha,
        "terrain_level_mean": terrain_level_mean,
    }
