"""Instinct-RL configs for pose-aligned quadruped depth parkour."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import InstinctRlActorCriticCfg, InstinctRlOnPolicyRunnerCfg, InstinctRlPpoAlgorithmCfg


@dataclass(kw_only=True)
class PoseAlignedBeliefPolicyCfg(InstinctRlActorCriticCfg):
  class_name: str = "instinct_mj.rl.pose_aligned_belief:PoseAlignedBeliefActorCritic"
  init_noise_std: float = 1.0
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  activation: str = "elu"
  depth_packet_component_name: str = "depth_packet"
  delta_pose_component_name: str = "delta_pose"
  gravity_component_name: str = "projected_gravity"
  depth_image_shape: tuple[int, int] = (48, 64)
  memory_channels: int = 8
  memory_height: int = 20
  memory_width: int = 26
  memory_x_range: tuple[float, float] = (-0.4, 2.1)
  memory_y_range: tuple[float, float] = (-1.0, 1.0)
  camera_fovy_deg: float = 70.9
  depth_range: tuple[float, float] = (0.0, 2.0)
  proprio_embedding_size: int = 64
  spatial_proprio_size: int = 16
  belief_decay: float = 0.97
  belief_temperature: float = 0.25


@dataclass(kw_only=True)
class QuadrupedBeliefPpoCfg(InstinctRlPpoAlgorithmCfg):
  class_name: str = "PPO"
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


@dataclass(kw_only=True)
class Go2DepthParkourRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  num_steps_per_env: int = 24
  max_iterations: int = 50_000
  save_interval: int = 500
  experiment_name: str = "go2_pose_aligned_depth_parkour"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(default_factory=PoseAlignedBeliefPolicyCfg)
  algorithm: object = field(default_factory=QuadrupedBeliefPpoCfg)


@dataclass(kw_only=True)
class A2DepthParkourRunnerCfg(Go2DepthParkourRunnerCfg):
  experiment_name: str = "a2_pose_aligned_depth_parkour"
