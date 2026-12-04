from __future__ import annotations

import os

from instinct_mj.rl import (
  InstinctRlActorCriticCfg,
  InstinctRlNormalizerCfg,
  InstinctRlOnPolicyRunnerCfg,
  InstinctRlPpoAlgorithmCfg,
)


def g1_blind_amp_rough_no_shoe_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
  motion_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../../../assets/motions/g1/blind_amp")
  )
  algorithm = InstinctRlPpoAlgorithmCfg(
    class_name="instinct_mj.rl.amp_ppo:AMPPPO",
    amp_motion_files=motion_dir,
    amp_num_preload_transitions=200_000,
    amp_reward_coef=0.1,
    amp_task_reward_lerp=0.75,
    amp_discr_hidden_dims=(1024, 512, 256),
    amp_body_names=(
      "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
      "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
      "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
      "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ),
    amp_anchor_name="torso_link",
    amp_replay_buffer_size=100_000,
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.005,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
    optimizer_class_name="Adam",
    clip_min_std=0.05,
  )
  return InstinctRlOnPolicyRunnerCfg(
    policy=InstinctRlActorCriticCfg(
      class_name="ActorCritic",
      init_noise_std=1.0,
      actor_hidden_dims=(512, 256, 128),
      critic_hidden_dims=(512, 256, 128),
      activation="elu",
    ),
    algorithm=algorithm,
    normalizers={
      "policy": InstinctRlNormalizerCfg(until=100_000_000),
      "critic": InstinctRlNormalizerCfg(until=100_000_000),
    },
    num_steps_per_env=24,
    max_iterations=50_000,
    save_interval=2_500,
    log_interval=10,
    experiment_name="g1_blind_amp_rough_no_shoe",
    run_name="rough-curriculum-stable",
    policy_observation_group="policy",
    critic_observation_group="critic",
  )
