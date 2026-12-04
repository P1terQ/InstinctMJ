from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi


def _quat_yaw(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat.unbind(dim=-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


class BlindAmpVelocityCommand(UniformVelocityCommand):
  """Velocity command using the original pelvis-root heading and metrics."""

  cfg: BlindAmpVelocityCommandCfg

  def __init__(self, cfg: BlindAmpVelocityCommandCfg, env):
    super().__init__(cfg, env)
    self._body_id = self.robot.body_names.index(cfg.body_name)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if self.cfg.in_place_turn_env_ratio > 0.0:
      # One draw makes standing, turning, and ordinary motion mutually exclusive.
      category = torch.rand(len(env_ids), device=self.device)
      standing = category < self.cfg.rel_standing_envs
      turning = (category >= self.cfg.rel_standing_envs) & (
        category < self.cfg.rel_standing_envs + self.cfg.in_place_turn_env_ratio
      )
      self.is_standing_env[env_ids] = standing
      special_ids = env_ids[standing | turning]
      self.is_heading_env[special_ids] = False
      self.is_world_env[special_ids] = False
      self.is_forward_env[special_ids] = False
      self.vel_command_b[special_ids] = 0.0
      turn_ids = env_ids[turning]
      yaw = torch.empty(len(turn_ids), device=self.device).uniform_(
        *self.cfg.in_place_turn_yaw_range
      )
      sign = torch.where(torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0)
      self.vel_command_b[turn_ids, 2] = yaw * sign
      self.vel_command_w[special_ids] = self.vel_command_b[special_ids]
    if self.cfg.low_speed_env_ratio <= 0.0:
      return
    r = torch.rand(len(env_ids), device=self.device)
    low_speed_ids = env_ids[r < self.cfg.low_speed_env_ratio]
    if len(low_speed_ids) == 0:
      return
    # Reserve an explicit portion of every rollout for precise low-speed,
    # lateral, and yaw tracking instead of relying on uniform sampling to hit
    # a narrow interval around zero.
    self.is_heading_env[low_speed_ids] = False
    self.is_standing_env[low_speed_ids] = False
    self.is_world_env[low_speed_ids] = False
    self.is_forward_env[low_speed_ids] = False
    ranges = self.cfg.low_speed_ranges
    low = torch.empty(len(low_speed_ids), device=self.device)
    self.vel_command_b[low_speed_ids, 0] = low.uniform_(*ranges["lin_vel_x"])
    self.vel_command_b[low_speed_ids, 1] = low.uniform_(*ranges["lin_vel_y"])
    self.vel_command_b[low_speed_ids, 2] = low.uniform_(*ranges["ang_vel_z"])
    self.vel_command_w[low_speed_ids] = self.vel_command_b[low_speed_ids]

  def _update_metrics(self) -> None:
    max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    quat_w = self.robot.data.body_link_quat_w[:, self._body_id]
    lin_vel_b = quat_apply_inverse(
      quat_w, self.robot.data.body_link_lin_vel_w[:, self._body_id]
    )
    ang_vel_b = quat_apply_inverse(
      quat_w, self.robot.data.body_link_ang_vel_w[:, self._body_id]
    )
    self.metrics["error_vel_xy"] += (
      torch.norm(self.vel_command_b[:, :2] - lin_vel_b[:, :2], dim=-1)
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - ang_vel_b[:, 2]) / max_command_step
    )

  def _update_command(self) -> None:
    if self.cfg.heading_command:
      heading = _quat_yaw(self.robot.data.body_link_quat_w[:, self._body_id])
      self.heading_error = wrap_to_pi(self.heading_target - heading)
      env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      self.vel_command_b[env_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[env_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    if self.is_world_env.any():
      world_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = _quat_yaw(
        self.robot.data.body_link_quat_w[world_ids, self._body_id]
      )
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[world_ids, 0]
      vy_w = self.vel_command_w[world_ids, 1]
      self.vel_command_b[world_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[world_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    standing_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_ids, :] = 0.0
    self.vel_command_w[standing_ids, :] = 0.0


@dataclass(kw_only=True)
class BlindAmpVelocityCommandCfg(UniformVelocityCommandCfg):
  body_name: str = "pelvis"
  low_speed_env_ratio: float = 0.0
  low_speed_ranges: dict = None
  in_place_turn_env_ratio: float = 0.0
  in_place_turn_yaw_range: tuple[float, float] = (0.3, 0.8)

  def build(self, env) -> BlindAmpVelocityCommand:
    return BlindAmpVelocityCommand(self, env)
