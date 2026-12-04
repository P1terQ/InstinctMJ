"""Instinct-RL configs for Route-v1 quadruped parkour tasks."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import (
  InstinctRlActorCriticCfg,
  InstinctRlOnPolicyRunnerCfg,
  InstinctRlPpoAlgorithmCfg,
)

from .instinct_rl_belief_cfg import PoseAlignedBeliefPolicyCfg, QuadrupedBeliefPpoCfg


def _teacher_policy_cfg() -> dict[str, object]:
  return {
    "init_noise_std": 1.0,
    "actor_hidden_dims": [512, 256, 128],
    "critic_hidden_dims": [512, 256, 128],
    "activation": "elu",
  }


@dataclass(kw_only=True)
class RouteTeacherRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  num_steps_per_env: int = 24
  max_iterations: int = 30_000
  save_interval: int = 500
  log_interval: int = 10
  experiment_name: str = "go2_route_parkour_teacher"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(
    default_factory=lambda: InstinctRlActorCriticCfg(
      class_name="ActorCritic",
      init_noise_std=1.0,
      actor_hidden_dims=(512, 256, 128),
      critic_hidden_dims=(512, 256, 128),
      activation="elu",
    )
  )
  algorithm: object = field(default_factory=QuadrupedBeliefPpoCfg)


@dataclass(kw_only=True)
class A2RouteTeacherRunnerCfg(RouteTeacherRunnerCfg):
  experiment_name: str = "a2_route_parkour_teacher"


@dataclass(kw_only=True)
class RouteOneStageRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  num_steps_per_env: int = 24
  max_iterations: int = 50_000
  save_interval: int = 500
  log_interval: int = 10
  experiment_name: str = "go2_route_depth_belief_one_stage"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(default_factory=PoseAlignedBeliefPolicyCfg)
  algorithm: object = field(default_factory=QuadrupedBeliefPpoCfg)


@dataclass(kw_only=True)
class A2RouteOneStageRunnerCfg(RouteOneStageRunnerCfg):
  experiment_name: str = "a2_route_depth_belief_one_stage"


@dataclass(kw_only=True)
class RouteStudentTppoCfg(InstinctRlPpoAlgorithmCfg):
  class_name: str = "TPPO"
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  entropy_coef: float = 0.01
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 2.0e-4
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0
  using_ppo: bool = False
  teacher_policy_class_name: str = "ActorCritic"
  teacher_policy: dict[str, object] = field(default_factory=_teacher_policy_cfg)
  label_action_with_critic_obs: bool = True
  teacher_act_prob: str | float = "exp"
  update_times_scale: int = 10_000
  distillation_loss_coef: float | str = 1.0
  distill_target: str = "mse_sum"


@dataclass(kw_only=True)
class RouteStudentRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  num_steps_per_env: int = 24
  max_iterations: int = 30_000
  save_interval: int = 500
  log_interval: int = 10
  experiment_name: str = "go2_route_depth_belief_student"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(default_factory=PoseAlignedBeliefPolicyCfg)
  algorithm: object = field(default_factory=RouteStudentTppoCfg)


@dataclass(kw_only=True)
class A2RouteStudentRunnerCfg(RouteStudentRunnerCfg):
  experiment_name: str = "a2_route_depth_belief_student"


@dataclass(kw_only=True)
class RouteSegmentMatchingPpoCfg(InstinctRlPpoAlgorithmCfg):
  class_name: str = "SegmentMatchingPPO"
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  entropy_coef: float = 0.01
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 2.0e-4
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0
  database_path: str | None = None
  matching_feature_components: tuple[str, ...] = (
    "height_scan",
    "command",
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "foot_contact",
  )
  max_database_segments: int | None = None
  match_chunk_size: int = 65536
  segment_act_prob: str | float = "linear"
  segment_act_prob_scale: int = 5000
  resample_segment_act_each_step: bool = True
  using_ppo: bool = True
  distillation_loss_coef: str | float = 1.0
  distillation_loss_scale: int = 10000
  distill_target: str = "mse_sum"


@dataclass(kw_only=True)
class RouteSegmentMatchingStudentRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  num_steps_per_env: int = 24
  max_iterations: int = 30_000
  save_interval: int = 500
  log_interval: int = 10
  experiment_name: str = "go2_route_depth_belief_segment_matching_student"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(default_factory=PoseAlignedBeliefPolicyCfg)
  algorithm: object = field(default_factory=RouteSegmentMatchingPpoCfg)


@dataclass(kw_only=True)
class A2RouteSegmentMatchingStudentRunnerCfg(RouteSegmentMatchingStudentRunnerCfg):
  experiment_name: str = "a2_route_depth_belief_segment_matching_student"
