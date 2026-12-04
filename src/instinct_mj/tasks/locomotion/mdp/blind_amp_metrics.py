from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


def _mask(env) -> torch.Tensor:
  mask = getattr(env.termination_manager, "_recovery_env_mask", None)
  if mask is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return mask


def recovery_env_fraction(env) -> torch.Tensor:
  return _mask(env).float().mean().expand(env.num_envs)


def recovery_upright_fraction(env) -> torch.Tensor:
  mask = _mask(env)
  robot = env.scene["robot"]
  pelvis_id = robot.body_names.index("pelvis")
  projected_gravity = quat_apply_inverse(
    robot.data.body_link_quat_w[:, pelvis_id], robot.data.gravity_vec_w
  )
  upright = (-projected_gravity[:, 2] > 0.5).float()
  value = upright[mask].mean() if torch.any(mask) else torch.zeros((), device=env.device)
  return value.expand(env.num_envs)


def recovery_mean_delay_steps(env) -> torch.Tensor:
  mask = _mask(env)
  counters = getattr(env.termination_manager, "_delay_counters", None)
  if counters is None or not torch.any(mask):
    value = torch.zeros((), device=env.device)
  else:
    value = counters[mask].float().mean()
  return value.expand(env.num_envs)
