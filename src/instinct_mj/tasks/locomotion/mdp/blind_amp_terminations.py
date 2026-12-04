from __future__ import annotations

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationManager
from mjlab.utils.lab_api.math import quat_apply_inverse


def blind_amp_body_height_below_minimum(
  env,
  minimum_height: float,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Match the original pelvis-root height termination on a torso-root model."""
  robot = env.scene[body_cfg.name]
  return robot.data.body_link_pos_w[:, body_cfg.body_ids[0], 2] < minimum_height


def blind_amp_bad_body_orientation(
  env,
  limit_angle: float,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Match the original root-orientation termination on the selected body."""
  robot = env.scene[body_cfg.name]
  projected_gravity = quat_apply_inverse(
    robot.data.body_link_quat_w[:, body_cfg.body_ids[0]], robot.data.gravity_vec_w
  )
  return torch.acos(-projected_gravity[:, 2]).abs() > limit_angle


class DelayedTerminationManager(TerminationManager):
  """Delay non-numerical terminations for the fixed recovery environments."""

  def __init__(
    self,
    base: TerminationManager,
    recovery_env_mask: torch.Tensor,
    max_delay_steps: int,
    immediate_termination_names: tuple[str, ...] = (),
  ) -> None:
    self.__dict__.update(base.__dict__)
    self._recovery_env_mask = recovery_env_mask
    self._delay_env_mask = recovery_env_mask
    self._delay_counters = torch.zeros_like(recovery_env_mask, dtype=torch.long)
    self._max_delay_steps = max_delay_steps
    unknown_names = set(immediate_termination_names) - set(self.active_terms)
    if unknown_names:
      raise ValueError(f"Unknown immediate termination terms: {sorted(unknown_names)}")
    self._immediate_termination_names = immediate_termination_names

  def compute(self) -> torch.Tensor:
    dones = super().compute()
    immediate_dones = torch.zeros_like(dones)
    for name in self._immediate_termination_names:
      immediate_dones |= self.get_term(name)
    self._delay_counters[immediate_dones] = 0

    delay_and_done = self._recovery_env_mask & dones & ~immediate_dones
    self._delay_counters[delay_and_done] += 1
    not_ready = delay_and_done & (self._delay_counters < self._max_delay_steps)
    self._terminated_buf[not_ready] = False

    ready = delay_and_done & (self._delay_counters >= self._max_delay_steps)
    self._delay_counters[ready] = 0
    self._delay_counters[self._recovery_env_mask & ~dones] = 0
    return self._truncated_buf | self._terminated_buf
