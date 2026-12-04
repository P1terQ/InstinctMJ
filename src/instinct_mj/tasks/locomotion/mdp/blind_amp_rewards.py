from __future__ import annotations

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat, quat_apply


def _actively_recovering(env) -> torch.Tensor:
  mask = getattr(env.termination_manager, "_recovery_env_mask", None)
  counters = getattr(env.termination_manager, "_delay_counters", None)
  if mask is None or counters is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return mask & (counters > 0)


def blind_amp_track_linear_velocity(env, std: float, command_name: str) -> torch.Tensor:
  robot = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  command_b = torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=-1)
  command_w = quat_apply(yaw_quat(robot.data.root_link_quat_w), command_b)
  error = torch.sum(torch.square(command_w - robot.data.root_link_lin_vel_w), dim=1)
  reward = torch.exp(-error / std**2)
  return torch.where(_actively_recovering(env), 0.0, reward)


def blind_amp_track_angular_velocity(env, std: float, command_name: str) -> torch.Tensor:
  robot = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  angular_w = robot.data.root_link_ang_vel_w
  angular_b = quat_apply_inverse(robot.data.root_link_quat_w, angular_w)
  error = torch.square(command[:, 2] - angular_w[:, 2]) + torch.sum(
    torch.square(angular_b[:, :2]), dim=1
  )
  reward = torch.exp(-error / std**2)
  return torch.where(_actively_recovering(env), 0.0, reward)


def blind_amp_track_root_height(
  env,
  std: float,
  recovery_ratio: float,
  desired_height: float,
  only_recovery: bool = False,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  robot = env.scene[body_cfg.name]
  current_height = robot.data.body_link_pos_w[:, body_cfg.body_ids[0], 2]
  reward = torch.exp(-torch.square(desired_height - current_height) / std**2)
  if only_recovery:
    return torch.where(_actively_recovering(env), reward * recovery_ratio, 0.0)
  return torch.where(_actively_recovering(env), reward * recovery_ratio, reward)


def blind_amp_body_ang_vel_xy(
  env, std: float, body_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  robot = env.scene[body_cfg.name]
  body_id = body_cfg.body_ids[0]
  angular_w = robot.data.body_link_ang_vel_w[:, body_id]
  angular_b = quat_apply_inverse(robot.data.body_link_quat_w[:, body_id], angular_w)
  reward = torch.exp(-torch.sum(torch.square(angular_b[:, :2]), dim=1) / std**2)
  return torch.where(_actively_recovering(env), 0.0, reward)


def blind_amp_feet_slip(
  env,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
  standing_only: bool = False,
  mask_recovery: bool = False,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  if standing_only:
    active = (torch.norm(command[:, :2], dim=1) < command_threshold) & (
      torch.abs(command[:, 2]) < command_threshold
    )
  else:
    active = (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > command_threshold
  if mask_recovery:
    active &= ~_actively_recovering(env)
  contact = sensor.data.found > 0
  slip = torch.norm(robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  return torch.sum(torch.square(torch.where(contact, slip, 0.0)), dim=1) * active
