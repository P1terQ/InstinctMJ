"""Matched transfer ablations using the corrected BlindScale action contract."""

from __future__ import annotations

from .instinct_rl_hybrid_cfg import (
  G1HybridTeacherStudentRunnerCfg,
  g1_parkour_hybrid_student_blind_scale_instinct_rl_cfg,
)


HYBRID_ABLATION_TASKS: dict[str, str] = {
  "full": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-Full-v0",
  "plain_dual": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-PlainDual-v0",
  "no_depth_transfer": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-NoDepthTransfer-v0",
  "no_blind_transfer": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-NoBlindTransfer-v0",
  "no_teacher_episodes": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-NoTeacherEpisodes-v0",
  "no_temporal": "Instinct-Parkour-Target-Amp-G1-Hybrid-Ablation-NoTemporal-v0",
}


def g1_parkour_hybrid_ablation_instinct_rl_cfg(variant: str) -> G1HybridTeacherStudentRunnerCfg:
  if variant not in HYBRID_ABLATION_TASKS:
    raise ValueError(f"Unknown hybrid ablation: {variant}")
  cfg = g1_parkour_hybrid_student_blind_scale_instinct_rl_cfg()
  cfg.max_iterations = 20_000
  # Pin teachers independently of future changes to production-task defaults.
  cfg.algorithm.blind_teacher_checkpoint = (
    "logs/instinct_rl/g1_parkour_aligned_blind_teacher/"
    "2026-10-09_19-15-44_10-9-aligned_blind/model_35000.pt"
  )
  cfg.algorithm.depth_teacher_checkpoint = (
    "logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/"
    "2026-10-28_14-05-59_10-28-no-step-stair-curriculum/model_28000.pt"
  )
  cfg.algorithm.student_initialization_checkpoint = cfg.algorithm.blind_teacher_checkpoint
  cfg.algorithm.student_normalization_checkpoint = cfg.algorithm.blind_teacher_checkpoint
  cfg.algorithm.transfer_blind_policy = variant not in ("plain_dual", "no_blind_transfer")
  cfg.algorithm.transfer_depth_encoder = variant not in ("plain_dual", "no_depth_transfer")
  if variant == "no_teacher_episodes":
    cfg.algorithm.depth_teacher_episode_fraction = 0.0
  if variant == "no_temporal":
    cfg.algorithm.temporal_distillation_coef = 0.0
  cfg.experiment_name = f"g1_parkour_hybrid_ablation_{variant}"
  cfg.run_name = variant
  return cfg
