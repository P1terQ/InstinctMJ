"""Instinct-RL config for G1 pose-aligned depth-belief parkour."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import InstinctRlActorCriticCfg

from .instinct_rl_amp_cfg import AmpAlgoCfg, G1ParkourPPORunnerCfg


@dataclass(kw_only=True)
class G1PoseAlignedBeliefPolicyCfg(InstinctRlActorCriticCfg):
  class_name: str = "instinct_mj.rl.pose_aligned_belief:PoseAlignedBeliefActorCritic"
  init_noise_std: float = 1.0
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  activation: str = "elu"
  depth_packet_component_name: str = "depth_packet"
  delta_pose_component_name: str = "delta_pose"
  gravity_component_name: str = "projected_gravity"
  depth_image_shape: tuple[int, int] = (18, 32)
  memory_channels: int = 8
  memory_height: int = 20
  memory_width: int = 26
  memory_x_range: tuple[float, float] = (-0.4, 2.1)
  memory_y_range: tuple[float, float] = (-1.0, 1.0)
  camera_fovy_deg: float = 58.29
  camera_image_shape: tuple[int, int] = (36, 64)
  camera_crop: tuple[int, int, int, int] = (18, 0, 16, 16)
  depth_range: tuple[float, float] = (0.0, 2.0)
  proprio_embedding_size: int = 64
  spatial_proprio_size: int = 16
  belief_decay: float = 0.97
  belief_temperature: float = 0.25


@dataclass(kw_only=True)
class G1DepthBeliefRunnerCfg(G1ParkourPPORunnerCfg):
  experiment_name: str = "g1_pose_aligned_depth_parkour"
  normalizers: dict = field(default_factory=dict)
  policy: object = field(default_factory=G1PoseAlignedBeliefPolicyCfg)
  algorithm: object = field(default_factory=AmpAlgoCfg)
