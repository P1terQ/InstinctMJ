"""Hybrid blind/perceptive teacher distillation configuration for G1."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import (
  InstinctRlActorCriticCfg,
  InstinctRlNormalizerCfg,
  InstinctRlOnPolicyRunnerCfg,
  InstinctRlPpoAlgorithmCfg,
)


_BLIND_TEACHER = (
  "logs/instinct_rl/g1_parkour_aligned_blind_teacher/"
  "2026-10-29_10-43-10_10-29-aligned-blind-action-scale/model_42500.pt"
)
_DEPTH_TEACHER = (
  "logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/"
  "2026-10-28_14-05-59_10-28-no-step-stair-curriculum/model_28000.pt"
)
@dataclass(kw_only=True)
class HybridPolicyCfg(InstinctRlActorCriticCfg):
  class_name: str = "instinct_mj.rl.hybrid_student:HybridDepthStudent"
  init_noise_std: float = 1.0
  actor_hidden_dims: tuple[int, ...] = (256, 128, 64)
  critic_hidden_dims: tuple[int, ...] = (256, 128, 64)
  activation: str = "elu"
  depth_latent_size: int = 128
  recurrent_depth: bool = False
  depth_encoder_config: dict = field(
    default_factory=lambda: {
      "channels": [4],
      "kernel_sizes": [3],
      "strides": [1],
      "hidden_sizes": [256, 256],
      "paddings": [1],
      "nonlinearity": "ReLU",
      "use_maxpool": True,
    }
  )


@dataclass(kw_only=True)
class AlignedBlindTeacherPolicyCfg(HybridPolicyCfg):
  blind_mode: bool = True


@dataclass(kw_only=True)
class RecurrentHybridPolicyCfg(HybridPolicyCfg):
  recurrent_depth: bool = True


@dataclass(kw_only=True)
class TeacherEncoderHybridPolicyCfg(HybridPolicyCfg):
  teacher_depth_encoder: bool = True


@dataclass(kw_only=True)
class NativeAmpHybridPolicyCfg(TeacherEncoderHybridPolicyCfg):
  native_amp_actor: bool = True
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)


@dataclass(kw_only=True)
class HybridAlgorithmCfg(InstinctRlPpoAlgorithmCfg):
  class_name: str = "instinct_mj.rl.hybrid_student:HybridTeacherPPO"
  blind_teacher_checkpoint: str = _BLIND_TEACHER
  depth_teacher_checkpoint: str = _DEPTH_TEACHER
  convert_depth_action_scale: bool = False
  blind_teacher_policy: dict = field(default_factory=dict)
  depth_teacher_policy: dict = field(default_factory=dict)
  distillation_loss_coef: float = 1.0
  blind_distillation_coef: float = 1.0
  depth_distillation_coef: float = 1.0
  blind_distillation_final_coef: float = 1.0
  depth_distillation_final_coef: float = 1.0
  distillation_decay_start_iteration: int = 0
  distillation_decay_end_iteration: int = 0
  attention_off_coef: float = 0.0
  attention_on_coef: float = 0.0
  attention_sparsity_coef: float = 0.0
  attention_min_visual_mass: float = 0.3
  disagreement_action_dim: int = 15
  disagreement_start_ratio: float = 1.0
  disagreement_full_ratio: float = 2.0
  disagreement_ema_decay: float = 0.99
  critical_importance_max: float = 1.0
  terrain_balanced_distillation: bool = False
  depth_teacher_episode_fraction: float = 0.25
  temporal_distillation_coef: float = 0.10
  temporal_distillation_horizon: int = 4
  dagger_replay_capacity: int = 8192
  dagger_replay_samples_per_iteration: int = 1024
  dagger_replay_batch_fraction: float = 0.10
  dagger_replay_loss_coef: float = 0.10
  command_curriculum_name: str = "base_velocity"
  command_curriculum_start_iteration: int = 10000
  command_curriculum_end_iteration: int = 20000
  command_curriculum_initial_ranges: dict = field(
    default_factory=lambda: {
      "perlin_rough": {
        "lin_vel_x": (-0.3, 1.2),
        "lin_vel_y": (-0.25, 0.25),
        "ang_vel_z": (-1.0, 1.0),
      },
    }
  )
  command_curriculum_final_ranges: dict = field(
    default_factory=lambda: {
      "perlin_rough": {
        "lin_vel_x": (-0.6, 1.8),
        "lin_vel_y": (-0.5, 0.5),
        "ang_vel_z": (-1.2, 1.2),
      },
    }
  )
  student_initialization_checkpoint: str | None = _BLIND_TEACHER
  transfer_blind_policy: bool = True
  transfer_depth_encoder: bool = True
  student_normalization_checkpoint: str | None = None
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  entropy_coef: float = 0.005
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 3.0e-4
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0


@dataclass(kw_only=True)
class G1HybridTeacherStudentRunnerCfg(InstinctRlOnPolicyRunnerCfg):
  policy: object = field(default_factory=HybridPolicyCfg)
  algorithm: object = field(default_factory=HybridAlgorithmCfg)
  normalizers: dict = field(
    default_factory=lambda: {
      "policy": InstinctRlNormalizerCfg(until=100_000_000),
      "critic": InstinctRlNormalizerCfg(until=100_000_000),
    }
  )
  num_steps_per_env: int = 24
  max_iterations: int = 80_000
  save_interval: int = 2_000
  log_interval: int = 10
  experiment_name: str = "g1_parkour_hybrid_student"
  policy_observation_group: str = "policy"
  critic_observation_group: str = "critic"


def g1_parkour_hybrid_student_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  return G1HybridTeacherStudentRunnerCfg()


def g1_parkour_hybrid_student_recurrent_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  cfg = G1HybridTeacherStudentRunnerCfg()
  cfg.policy = RecurrentHybridPolicyCfg()
  cfg.algorithm.dagger_replay_capacity = 0
  cfg.algorithm.dagger_replay_samples_per_iteration = 0
  cfg.algorithm.dagger_replay_batch_fraction = 0.0
  cfg.algorithm.dagger_replay_loss_coef = 0.0
  cfg.experiment_name = "g1_parkour_hybrid_student_recurrent"
  return cfg


def g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  cfg = G1HybridTeacherStudentRunnerCfg()
  cfg.policy = TeacherEncoderHybridPolicyCfg()
  cfg.algorithm.dagger_replay_capacity = 0
  cfg.algorithm.dagger_replay_samples_per_iteration = 0
  cfg.algorithm.dagger_replay_batch_fraction = 0.0
  cfg.algorithm.dagger_replay_loss_coef = 0.0
  cfg.normalizers = {
    "policy": InstinctRlNormalizerCfg(until=0),
    "critic": InstinctRlNormalizerCfg(until=0),
  }
  cfg.experiment_name = "g1_parkour_hybrid_student_teacher_encoder"
  return cfg


def g1_parkour_hybrid_student_blind_scale_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  cfg = g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg()
  blind_checkpoint = (
    "logs/instinct_rl/g1_parkour_aligned_blind_teacher/"
    "2026-10-09_19-15-44_10-9-aligned_blind/model_35000.pt"
  )
  cfg.algorithm.blind_teacher_checkpoint = blind_checkpoint
  cfg.algorithm.student_initialization_checkpoint = blind_checkpoint
  cfg.algorithm.convert_depth_action_scale = True
  cfg.experiment_name = "g1_parkour_hybrid_student_blind_scale"
  return cfg


def g1_parkour_hybrid_student_no_shoe_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  """No-shoe hybrid student using the native AMP blind teacher and new depth teacher."""
  cfg = g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg()
  cfg.policy = NativeAmpHybridPolicyCfg()
  blind_checkpoint = (
    "logs/instinct_rl/g1_blind_amp_rough_no_shoe/"
    "2026-10-06_22-41-19_amp-aligned-v2/model_42500.pt"
  )
  depth_checkpoint = (
    "logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/"
    "2026-11-30_21-41-31_noshoe-foot-volume-expanded/model_52000.pt"
  )
  cfg.algorithm.blind_teacher_checkpoint = blind_checkpoint
  cfg.algorithm.depth_teacher_checkpoint = depth_checkpoint
  cfg.algorithm.student_initialization_checkpoint = blind_checkpoint
  cfg.algorithm.convert_depth_action_scale = True
  cfg.experiment_name = "g1_parkour_hybrid_student_no_shoe"
  cfg.run_name = "noshoe-blind42500-depth35000"
  return cfg


def g1_parkour_hybrid_student_native_amp_instinct_rl_cfg() -> G1HybridTeacherStudentRunnerCfg:
  cfg = g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg()
  cfg.policy = NativeAmpHybridPolicyCfg()
  blind_checkpoint = (
    "logs/instinct_rl/g1_blind_amp_rough_no_shoe/"
    "2026-10-06_22-41-19_amp-aligned-v2/model_42500.pt"
  )
  cfg.algorithm.blind_teacher_checkpoint = blind_checkpoint
  cfg.algorithm.student_initialization_checkpoint = blind_checkpoint
  cfg.algorithm.depth_teacher_checkpoint = (
    "logs/instinct_rl/g1_parkour_shoe_edge_curriculum/"
    "2026-11-07_15-30-29_11-7-stumblevolume-tuneslope/model_28000.pt"
  )
  cfg.algorithm.convert_depth_action_scale = True
  cfg.experiment_name = "g1_parkour_hybrid_student_native_amp_shoe"
  cfg.run_name = "native-amp42500-depth28000"
  return cfg


def g1_parkour_aligned_blind_teacher_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
  from instinct_mj.tasks.locomotion.config.g1.blind_amp_rl_cfg import (
    g1_blind_amp_rough_no_shoe_instinct_rl_cfg,
  )

  cfg = g1_blind_amp_rough_no_shoe_instinct_rl_cfg()
  cfg.policy = AlignedBlindTeacherPolicyCfg()
  cfg.experiment_name = "g1_parkour_aligned_blind_teacher"
  cfg.run_name = "student-contract"
  return cfg


def g1_parkour_aligned_blind_teacher_shoe_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
  """Configuration for the aligned blind teacher with the shoe robot model."""
  cfg = g1_parkour_aligned_blind_teacher_instinct_rl_cfg()
  cfg.experiment_name = "g1_parkour_aligned_blind_teacher_shoe"
  cfg.run_name = "shoe-blind-teacher"
  return cfg


def g1_parkour_aligned_blind_teacher_shoe_omni_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
  cfg = g1_parkour_aligned_blind_teacher_shoe_instinct_rl_cfg()
  cfg.experiment_name = "g1_parkour_aligned_blind_teacher_shoe_omni"
  cfg.run_name = "shoe-blind-omni-low-speed"
  return cfg


def g1_parkour_aligned_blind_teacher_shoe_stand_turn_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
  cfg = g1_parkour_aligned_blind_teacher_shoe_instinct_rl_cfg()
  cfg.experiment_name = "g1_parkour_aligned_blind_teacher_shoe_stand_turn"
  cfg.run_name = "shoe-blind-stand-turn"
  return cfg
