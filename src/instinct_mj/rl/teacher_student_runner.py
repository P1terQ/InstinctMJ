"""Instinct-RL runner extensions for privileged teacher distillation."""

from __future__ import annotations

import copy

from .compact_runner import CompactOnPolicyRunner


class PrivilegedTeacherStudentRunner(CompactOnPolicyRunner):
  """Populate the TPPO teacher format from the environment's critic observation."""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    train_cfg = copy.deepcopy(train_cfg)
    teacher_logdir = train_cfg["algorithm"].get("teacher_logdir")
    if log_dir is not None and not teacher_logdir:
      raise ValueError(
        "Student training requires --agent.algorithm.teacher_logdir pointing to a trained teacher run."
      )
    obs_format = env.get_obs_format()
    teacher_policy = train_cfg["algorithm"]["teacher_policy"]
    teacher_obs_format = copy.deepcopy(obs_format["critic"])
    teacher_policy["obs_format"] = {
      "policy": teacher_obs_format,
      "critic": copy.deepcopy(teacher_obs_format),
    }
    teacher_policy["num_actions"] = env.num_actions
    teacher_policy["num_rewards"] = env.num_rewards
    super().__init__(env, train_cfg, log_dir=log_dir, device=device)
    if not teacher_logdir:
      self.alg.teacher_policy_normalizer = None
