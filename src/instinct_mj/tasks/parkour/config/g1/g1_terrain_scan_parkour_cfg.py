"""G1 terrain-scan parkour configuration."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, SceneEntityCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

import instinct_mj.envs.mdp as envs_mdp
import instinct_mj.tasks.parkour.mdp as parkour_mdp

from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_final_cfg


_TERRAIN_SCAN_FORWARD_OFFSET = 0.50


@dataclass
class ForwardOffsetGridPatternCfg(GridPatternCfg):
  """Grid ray pattern shifted forward in the robot yaw frame."""

  x_offset: float = _TERRAIN_SCAN_FORWARD_OFFSET

  def generate_rays(
    self,
    mj_model: mujoco.MjModel | None,
    device: str,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    local_offsets, local_directions = super().generate_rays(mj_model, device)
    local_offsets[:, 0] += self.x_offset
    return local_offsets, local_directions


def _terrain_scan_sensor_cfg(*, play: bool) -> RayCastSensorCfg:
  return RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    pattern=ForwardOffsetGridPatternCfg(
      size=(1.6, 0.9),
      resolution=0.1,
      x_offset=_TERRAIN_SCAN_FORWARD_OFFSET,
    ),
    ray_alignment="yaw",
    max_distance=5.0,
    include_geom_groups=(0,),
    debug_vis=play,
  )


def _scan_noise_params() -> dict[str, object]:
  return {
    "sensor_name": "terrain_scan",
    "initial_noise_alpha": 0.0,
    "height_measurements_per_env_resampling_s": 1.0,
    "height_measurements_per_step_z_noise_std": 0.02,
    "height_measurements_per_env_noise_prob": 0.3,
    "height_measurements_per_env_z_noise_std": 0.05,
    "scan_map_tilt_prob": 0.3,
    "scan_map_tilt_max_rad": 0.07,
    "scan_dropout_prob": 0.04,
    "scan_outlier_prob": 0.02,
    "scan_outlier_std": 0.25,
    "scan_dist_noise_scale": 0.05,
    "scan_delay_prob_start": 0.2,
    "scan_delay_prob_end": 0.8,
    "scan_delay_min_steps": 5,
    "scan_delay_max_steps": 9,
  }


def set_g1_terrain_scan_clean_scan(cfg: ManagerBasedRlEnvCfg) -> None:
  """Use clean terrain scan as the policy input and disable scan-noise curriculum."""
  sensor_names = tuple(sensor.name for sensor in cfg.scene.sensors)
  if "terrain_scan" not in sensor_names:
    raise ValueError("Clean terrain scan ablation requires an env cfg with a `terrain_scan` sensor.")

  policy_cfg = cfg.observations["policy"]
  if "height_scan" not in policy_cfg.terms:
    raise ValueError("Clean terrain scan ablation requires policy observation term `height_scan`.")
  policy_cfg.terms["height_scan"].func = envs_mdp.height_scan
  policy_cfg.terms["height_scan"].params = {"sensor_name": "terrain_scan"}
  policy_cfg.terms["height_scan"].noise = None

  cfg.curriculum.pop("scan_noise_alpha", None)


def g1_terrain_scan_parkour_env_cfg(
  *,
  play: bool = False,
  shoe: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Build the G1 parkour task with a noisy terrain-scan policy input."""
  cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=shoe)

  cfg.scene.sensors = tuple(sensor for sensor in cfg.scene.sensors if sensor.name != "camera")
  cfg.scene.sensors = cfg.scene.sensors + (_terrain_scan_sensor_cfg(play=play),)
  cfg.events.pop("random_camera_offsets", None)

  command_cfg = cfg.commands["base_velocity"]
  command_cfg.debug_vis = play
  command_cfg.patch_vis = False

  policy_cfg = cfg.observations["policy"]
  policy_cfg.terms.pop("depth_image", None)
  policy_cfg.terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan if play else parkour_mdp.noisy_height_scan,
    params={"sensor_name": "terrain_scan"} if play else _scan_noise_params(),
    noise=None,
    scale=0.2,
  )
  policy_cfg.enable_corruption = not play

  critic_cfg = cfg.observations["critic"]
  critic_cfg.terms.pop("depth_image", None)
  critic_cfg.terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    noise=None,
    scale=0.2,
  )
  critic_cfg.enable_corruption = False

  for term in policy_cfg.terms.values():
    if term.func is envs_mdp.base_ang_vel:
      term.noise = UniformNoiseCfg(n_min=-0.2, n_max=0.2)

  reset_pose_range = cfg.events["reset_base"].params["pose_range"]
  reset_pose_range["x"] = (-0.2, 0.2)
  reset_pose_range["y"] = (-0.2, 0.2)
  reset_pose_range["yaw"] = (-0.6, 0.6)

  if play:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=parkour_mdp.tracking_exp_vel,
        params={
          "lin_vel_threshold": (0.3, 0.6),
          "ang_vel_threshold": (0.0, 0.0),
        },
      ),
      "scan_noise_alpha": CurriculumTermCfg(
        func=parkour_mdp.terrain_scan_noise_alpha,
        params={
          "observation_group": "policy",
          "observation_term": "height_scan",
          "start_level": 2,
          "end_level": 6,
        },
      ),
    }

  return cfg
