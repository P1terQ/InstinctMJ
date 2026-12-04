"""G1 pose-aligned recurrent depth-belief parkour configuration."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg

import instinct_mj.envs.mdp as envs_mdp
from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from instinct_mj.utils.noise import DepthNormalizationCfg, DepthSkyArtifactNoiseCfg, DepthSteroNoiseCfg

from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_final_cfg


def g1_depth_belief_env_cfg(
  *,
  play: bool = False,
  shoe: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Build the G1 AMP task with single-frame depth and pose-aligned memory."""
  cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=shoe)

  camera = next(sensor for sensor in cfg.scene.sensors if sensor.name == "camera")
  assert isinstance(camera, NoisyGroupedRayCasterCameraCfg)
  camera.ray_alignment = "base"
  camera.update_period = 0.1
  camera.max_distance = 2.0
  camera.data_histories = {}
  camera.noise_pipeline = {
    "crop_and_resize": camera.noise_pipeline["crop_and_resize"],
    "stereo": DepthSteroNoiseCfg(
      stero_far_distance=1.8,
      stero_min_distance=0.12,
      stero_far_noise_std=0.08,
      stero_near_noise_std=0.02,
      stero_full_block_artifacts_prob=0.004,
      stero_full_block_values=[0.0, 0.25, 0.5, 1.0, 2.0],
      stero_full_block_height_mean_std=[9.0, 0.3],
      stero_full_block_width_mean_std=[1.0, 0.1],
      stero_half_block_value=2.0,
    ),
    "sky_artifact": DepthSkyArtifactNoiseCfg(
      sky_artifacts_prob=0.0001,
      sky_artifacts_far_distance=1.8,
    ),
    "gaussian_blur": camera.noise_pipeline["gaussian_blur"],
    "depth_normalization": DepthNormalizationCfg(
      depth_range=(0.0, 2.0),
      normalize=True,
      output_range=(0.0, 1.0),
    ),
  }
  cfg.scene.num_envs = 64 if play else 512
  cfg.decimation = 4
  cfg.sim.mujoco.timestep = 0.005

  policy_cfg = cfg.observations["policy"]
  for name, term in policy_cfg.terms.items():
    if name != "depth_image":
      term.history_length = 1
      term.flatten_history_dim = True
  policy_cfg.terms.pop("depth_image")
  policy_cfg.terms["delta_pose"] = ObservationTermCfg(
    func=envs_mdp.base_delta_pose,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  policy_cfg.terms["depth_packet"] = ObservationTermCfg(
    func=envs_mdp.pose_aligned_depth_packet,
    params={
      "sensor_cfg": SceneEntityCfg("camera"),
      "asset_cfg": SceneEntityCfg("robot"),
      "data_type": "distance_to_image_plane_noised",
      "latency_steps": (4, 7),
      "latency_resampling_time_s": 5.0,
    },
    noise=None,
  )

  critic_cfg = cfg.observations["critic"]
  for name, term in critic_cfg.terms.items():
    if name != "depth_image":
      term.history_length = 1
      term.flatten_history_dim = True
  critic_cfg.terms["depth_image"] = ObservationTermCfg(
    func=envs_mdp.visualizable_image,
    params={
      "sensor_cfg": SceneEntityCfg("camera"),
      "data_type": "distance_to_image_plane_noised",
      "debug_vis": False,
    },
  )
  cfg.events["random_camera_offsets"] = EventTermCfg(
    func=envs_mdp.randomize_camera_offsets,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("camera"),
      "offset_pose_ranges": {
        "x": (-0.005, 0.005),
        "y": (-0.005, 0.005),
        "z": (-0.01, 0.01),
        "roll": (-math.radians(3.0), math.radians(3.0)),
        "pitch": (-math.radians(5.0), math.radians(5.0)),
        "yaw": (-math.radians(3.0), math.radians(3.0)),
      },
    },
  )
  return cfg
