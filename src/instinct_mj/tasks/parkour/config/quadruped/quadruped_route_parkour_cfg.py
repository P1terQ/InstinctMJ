"""Goal-conditioned Route-v1 parkour environments for Go2 and A2."""

from __future__ import annotations

import copy
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  CurriculumTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)

from instinct_mj.monitors import MonitorTermCfg
from instinct_mj.tasks.parkour import mdp as parkour_mdp
from instinct_mj.tasks.parkour.mdp.commands import PoseVelocityCommandCfg

from .quadruped_depth_parkour_cfg import (
  quadruped_depth_parkour_env_cfg,
  quadruped_depth_terrain_cfg,
)


RobotName = Literal["go2", "a2"]
ObservationMode = Literal["depth", "teacher"]


def _route_terrain_cfg(*, play: bool):
  terrain_cfg = quadruped_depth_terrain_cfg(play=play)
  for terrain_name, sub_terrain_cfg in terrain_cfg.sub_terrains.items():
    target_cfg = sub_terrain_cfg.flat_patch_sampling["target"]
    if terrain_name == "perlin_rough_stand":
      target_cfg.x_range = (-0.25, 0.25)
      target_cfg.y_range = (-0.25, 0.25)
    elif terrain_name == "square_gaps":
      target_cfg.x_range = (2.8, 3.2)
      target_cfg.y_range = (-0.3, 0.3)
      sub_terrain_cfg.gap_distance_range = (0.05, 0.55)
    elif terrain_name in ("pyramid_stairs", "pyramid_stairs_inv"):
      target_cfg.x_range = (3.55, 3.75)
      target_cfg.y_range = (-0.5, 0.5)
      sub_terrain_cfg.step_width = 0.50
    else:
      target_cfg.x_range = (2.8, 3.2)
      target_cfg.y_range = (-1.0, 1.0)
  return terrain_cfg


def _route_velocity_ranges(robot_name: RobotName) -> dict[str, dict[str, tuple[float, float]]]:
  forward_range = (0.4, 0.9) if robot_name == "go2" else (0.3, 0.8)
  gap_forward_range = (0.5, 0.9) if robot_name == "go2" else (0.4, 0.8)
  moving = {
    "lin_vel_x": forward_range,
    "lin_vel_y": (0.0, 0.0),
    "ang_vel_z": (-1.0, 1.0),
  }
  gap = {
    "lin_vel_x": gap_forward_range,
    "lin_vel_y": (0.0, 0.0),
    "ang_vel_z": (-1.0, 1.0),
  }
  return {
    "perlin_rough": copy.deepcopy(moving),
    "perlin_rough_stand": {
      "lin_vel_x": (0.0, 0.0),
      "lin_vel_y": (0.0, 0.0),
      "ang_vel_z": (0.0, 0.0),
    },
    "square_gaps": copy.deepcopy(gap),
    "pyramid_stairs": copy.deepcopy(moving),
    "pyramid_stairs_high": copy.deepcopy(moving),
    "pyramid_stairs_inv": copy.deepcopy(moving),
    "pyramid_stairs_inv_high": copy.deepcopy(moving),
    "hf_pyramid_slope_inv": copy.deepcopy(moving),
  }


def quadruped_route_parkour_env_cfg(
  robot_name: RobotName,
  *,
  observation_mode: ObservationMode,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = quadruped_depth_parkour_env_cfg(robot_name, play=play)
  cfg.scene.terrain.terrain_generator = _route_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = 1

  cfg.commands = {
    "base_velocity": PoseVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=play,
      velocity_control_stiffness=2.0,
      heading_control_stiffness=2.0,
      rel_standing_envs=0.0,
      ranges=PoseVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 0.0),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-1.0, 1.0),
      ),
      random_velocity_terrain=["perlin_rough_stand"],
      velocity_ranges=_route_velocity_ranges(robot_name),
      only_positive_lin_vel_x=True,
      lin_vel_threshold=0.0,
      ang_vel_threshold=0.0,
      target_dis_threshold=0.4,
      route_state_enabled=True,
      success_hold_time_s=0.1,
      success_upright_threshold=0.7,
      stall_window_s=1.0,
      stall_min_progress=0.1,
      stall_command_threshold=0.2,
    )
  }

  for observation_cfg in cfg.observations.values():
    command_term = observation_cfg.terms.get("command")
    if command_term is not None:
      command_term.params["command_name"] = "base_velocity"

  policy_cfg = cfg.observations["policy"]
  policy_cfg.terms.pop("base_lin_vel", None)
  if observation_mode == "teacher":
    cfg.observations["policy"] = copy.deepcopy(cfg.observations["critic"])
    cfg.observations["policy"].enable_corruption = False
    cfg.scene.sensors = tuple(sensor for sensor in cfg.scene.sensors if sensor.name != "camera")
    cfg.events.pop("random_camera_offsets", None)

  for reward_cfg in cfg.rewards.values():
    if "command_name" in reward_cfg.params:
      reward_cfg.params["command_name"] = "base_velocity"
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_angular_velocity"].weight = 1.0
  cfg.rewards["action_rate_l2"].weight = -0.2
  cfg.rewards["foot_stumble"].weight = -1.0
  cfg.rewards["foot_edge"] = RewardTermCfg(
    func=parkour_mdp.foot_edge,
    weight=-0.2,
    params={
      "contact_sensor_name": "feet_ground_contact",
      "height_sensor_name": "foot_height_scan",
      "command_name": "base_velocity",
    },
  )
  cfg.rewards["goal_progress"] = RewardTermCfg(
    func=parkour_mdp.goal_progress,
    weight=2.0,
    params={"command_name": "base_velocity", "max_abs_speed": 1.0},
  )
  cfg.rewards["goal_success"] = RewardTermCfg(
    func=parkour_mdp.goal_success,
    weight=8.0,
    params={"command_name": "base_velocity"},
  )
  cfg.rewards["goal_stall"] = RewardTermCfg(
    func=parkour_mdp.goal_stall,
    weight=-2.0,
    params={"command_name": "base_velocity"},
  )
  cfg.rewards["route_overspeed"] = RewardTermCfg(
    func=parkour_mdp.route_overspeed,
    weight=-2.0,
    params={"command_name": "base_velocity", "margin": 0.2},
  )

  cfg.terminations["route_success"] = TerminationTermCfg(
    func=parkour_mdp.route_goal_reached,
    params={"command_name": "base_velocity"},
  )
  if play:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=parkour_mdp.terrain_levels_route_success,
        params={"command_name": "base_velocity"},
      )
    }

  reset_pose_range = cfg.events["reset_base"].params["pose_range"]
  reset_pose_range["x"] = (-0.2, 0.2)
  reset_pose_range["y"] = (-0.2, 0.2)
  reset_pose_range["yaw"] = (-0.6, 0.6)

  cfg.monitors = {
    "parkour": MonitorTermCfg(
      func=parkour_mdp.ParkourRouteMonitorTerm,
      params={"command_name": "base_velocity"},
    )
  }
  return cfg


def go2_route_depth_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_route_parkour_env_cfg("go2", observation_mode="depth", play=play)


def a2_route_depth_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_route_parkour_env_cfg("a2", observation_mode="depth", play=play)


def go2_route_teacher_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_route_parkour_env_cfg("go2", observation_mode="teacher", play=play)


def a2_route_teacher_parkour_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  return quadruped_route_parkour_env_cfg("a2", observation_mode="teacher", play=play)
