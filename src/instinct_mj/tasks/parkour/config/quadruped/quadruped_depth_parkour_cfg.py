"""Shared Go2/A2 depth-parkour environment configuration."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  PinholeCameraPatternCfg,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.viewer import ViewerConfig

import instinct_mj.envs.mdp as envs_mdp
from instinct_mj.assets.unitree_quadrupeds import get_a2_robot_cfg, get_go2_robot_cfg
from instinct_mj.tasks.parkour import mdp as parkour_mdp
from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from instinct_mj.tasks.parkour.config.parkour_env_cfg import (
  ROUGH_TERRAINS_CFG,
  ROUGH_TERRAINS_CFG_PLAY,
  _edit_parkour_scene_spec,
)
from instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from instinct_mj.terrains.terrain_importer_cfg import TerrainImporterCfg
from instinct_mj.utils.noise import (
  DepthNormalizationCfg,
  DepthSkyArtifactNoiseCfg,
  DepthSteroNoiseCfg,
  GaussianBlurNoiseCfg,
)


RobotName = Literal["go2", "a2"]

_FOOT_NAMES = ("FR", "FL", "RR", "RL")
_FOOT_GEOMS = tuple(f"{name}_foot_collision" for name in _FOOT_NAMES)
_FOOT_SITES = _FOOT_NAMES
_EXCLUDED_DEPTH_TERRAINS = ("boxes", "dense_boxes")
_TERRAIN_SCAN_FORWARD_OFFSET = 0.40


@dataclass
class ForwardOffsetGridPatternCfg(GridPatternCfg):
  """Grid ray pattern shifted forward in the robot yaw frame."""

  x_offset: float = _TERRAIN_SCAN_FORWARD_OFFSET

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    local_offsets, local_directions = super().generate_rays(mj_model, device)
    local_offsets[:, 0] += self.x_offset
    return local_offsets, local_directions


def quadruped_depth_terrain_cfg(*, play: bool) -> FiledTerrainGeneratorCfg:
  terrain_cfg = copy.deepcopy(ROUGH_TERRAINS_CFG_PLAY if play else ROUGH_TERRAINS_CFG)
  for terrain_name in _EXCLUDED_DEPTH_TERRAINS:
    terrain_cfg.sub_terrains.pop(terrain_name)
  terrain_cfg.num_cols = 20
  return terrain_cfg


def _camera_cfg(robot_name: RobotName) -> NoisyGroupedRayCasterCameraCfg:
  if robot_name == "go2":
    camera_position = (0.25, 0.0, 0.10)
    pitch = math.radians(10.0)
  else:
    camera_position = (0.34, 0.0, 0.08)
    pitch = math.radians(25.0)
  return NoisyGroupedRayCasterCameraCfg(
    name="camera",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    pattern=PinholeCameraPatternCfg(width=64, height=48, fovy=70.9),
    ray_alignment="base",
    offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
      pos=camera_position,
      rot=(math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0),
      convention="world",
    ),
    data_types=["distance_to_image_plane"],
    update_period=0.1,
    depth_clipping_behavior="max",
    noise_pipeline={
      "stereo": DepthSteroNoiseCfg(
        stero_far_distance=1.8,
        stero_min_distance=0.12,
        stero_far_noise_std=0.08,
        stero_near_noise_std=0.02,
        stero_full_block_artifacts_prob=0.004,
        stero_full_block_values=[0.0, 0.25, 0.5, 1.0, 2.0],
        stero_full_block_height_mean_std=[25.0, 0.6],
        stero_full_block_width_mean_std=[1.2, 0.1],
        stero_half_block_value=2.0,
      ),
      "sky_artifact": DepthSkyArtifactNoiseCfg(
        sky_artifacts_prob=0.0001,
        sky_artifacts_far_distance=1.8,
      ),
      "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=0.8),
      "depth_normalization": DepthNormalizationCfg(
        depth_range=(0.0, 2.0),
        normalize=True,
        output_range=(0.0, 1.0),
      ),
    },
    min_distance=0.05,
    max_distance=2.0,
    exclude_parent_body=True,
    debug_vis=False,
  )


def quadruped_depth_parkour_env_cfg(
  robot_name: RobotName,
  *,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build a velocity-conditioned depth parkour task for Go2 or A2."""
  cfg = make_velocity_env_cfg()
  cfg.monitors = {}
  cfg.scene.num_envs = 32 if play else 512
  cfg.scene.extent = 2.5
  robot_cfg = get_go2_robot_cfg() if robot_name == "go2" else get_a2_robot_cfg()
  for actuator_cfg in robot_cfg.articulation.actuators:
    actuator_cfg.delay_min_lag = 4
    actuator_cfg.delay_max_lag = 4
  cfg.scene.entities = {"robot": robot_cfg}
  cfg.scene.spec_fn = _edit_parkour_scene_spec
  cfg.scene.terrain = TerrainImporterCfg(
    terrain_type="hacked_generator",
    terrain_generator=quadruped_depth_terrain_cfg(play=play),
    max_init_terrain_level=3,
  )

  terrain_scan: RayCastSensorCfg | None = None
  foot_height_scan: TerrainHeightSensorCfg | None = None
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "base_link"
      sensor.pattern = ForwardOffsetGridPatternCfg(
        size=(1.6, 1.0),
        resolution=0.1,
        x_offset=_TERRAIN_SCAN_FORWARD_OFFSET,
      )
      sensor.debug_vis = False
      terrain_scan = sensor
    elif sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(ObjRef(type="site", name=name, entity="robot") for name in _FOOT_SITES)
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)
      sensor.debug_vis = False
      foot_height_scan = sensor
  assert terrain_scan is not None and foot_height_scan is not None

  feet_ground_contact = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=_FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    history_length=3,
  )
  illegal_contact = ContactSensorCfg(
    name="illegal_contact",
    primary=ContactMatch(mode="body", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=3,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_contact,
    illegal_contact,
    _camera_cfg(robot_name),
  )

  joint_action = cfg.actions["joint_pos"]
  assert isinstance(joint_action, JointPositionActionCfg)
  joint_action.scale = 0.25 if robot_name == "go2" else 0.30

  twist_command = cfg.commands["twist"]
  assert isinstance(twist_command, UniformVelocityCommandCfg)
  twist_command.rel_standing_envs = 0.05
  twist_command.rel_heading_envs = 0.3
  twist_command.rel_forward_envs = 0.7
  twist_command.ranges.lin_vel_x = (0.3, 0.8) if robot_name == "go2" else (0.2, 0.8)
  twist_command.ranges.lin_vel_y = (0.0, 0.0)
  twist_command.ranges.ang_vel_z = (-0.5, 0.5)

  policy_cfg = cfg.observations.pop("actor")
  policy_cfg.terms.pop("height_scan")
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
  policy_cfg.concatenate_terms = False
  policy_cfg.enable_corruption = not play
  cfg.observations["policy"] = policy_cfg
  critic_cfg = cfg.observations["critic"]
  critic_cfg.concatenate_terms = False
  critic_cfg.enable_corruption = False

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = _FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["random_camera_offsets"] = EventTermCfg(
    func=envs_mdp.randomize_camera_offsets,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("camera"),
      "offset_pose_ranges": {
        "x": (-0.01, 0.01),
        "y": (-0.003, 0.003),
        "z": (-0.02, 0.02),
        "roll": (-0.05, 0.05),
        "pitch": (-math.radians(5.0), math.radians(5.0)),
        "yaw": (-0.05, 0.05),
      },
    },
  )
  cfg.rewards["pose"].params["std_standing"] = {
    ".*(hip|thigh)_joint": 0.05,
    ".*calf_joint": 0.10,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    ".*(hip|thigh)_joint": 0.30,
    ".*calf_joint": 0.60,
  }
  cfg.rewards["pose"].params["std_running"] = copy.deepcopy(cfg.rewards["pose"].params["std_walking"])
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = _FOOT_SITES
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = _FOOT_SITES
  cfg.rewards["foot_stumble"] = RewardTermCfg(
    func=parkour_mdp.foot_stumble,
    weight=-0.5,
    params={"sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["air_time"].weight = 0.5
  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.01
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": "illegal_contact"},
  )

  if play:
    cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
    cfg.viewer.entity_name = "robot"
    cfg.viewer.body_name = "base_link"
    cfg.viewer.distance = 2.0
  else:
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.lookat = (0.0, 0.0, 0.0)
    cfg.viewer.distance = 15.0
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 700
  cfg.sim.mujoco.ccd_iterations = 128
  cfg.decimation = 4
  cfg.sim.mujoco.timestep = 0.005
  cfg.episode_length_s = 20.0

  if play:
    cfg.episode_length_s = 1.0e9
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.terminations.pop("out_of_terrain_bounds", None)
    if cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False

  return cfg


def go2_depth_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_depth_parkour_env_cfg("go2", play=play)


def a2_depth_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_depth_parkour_env_cfg("a2", play=play)
