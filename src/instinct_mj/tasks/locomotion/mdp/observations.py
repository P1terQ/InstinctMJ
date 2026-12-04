"""Common functions that can be used to define observations for locomotion."""

from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.envs.mdp import builtin_sensor, joint_pos_rel, joint_vel_rel, last_action


def joint_vel(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Joint velocity in the articulation frame."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def blind_amp_body_projected_gravity(
    env,
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """World gravity direction expressed in the selected body's frame."""
    asset: Entity = env.scene[body_cfg.name]
    body_id = body_cfg.body_ids[0]
    return quat_apply_inverse(
        asset.data.body_link_quat_w[:, body_id], asset.data.gravity_vec_w
    )


def native_amp_proprio(
    env,
    command_name: str,
    body_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """One unscaled AMP frame; a four-frame term history gives time-major input."""
    return torch.cat(
        (
            builtin_sensor(env, sensor_name="robot/imu_ang_vel"),
            blind_amp_body_projected_gravity(env, body_cfg=body_cfg),
            env.command_manager.get_command(command_name),
            joint_pos_rel(env),
            joint_vel_rel(env),
            last_action(env),
        ),
        dim=-1,
    )
