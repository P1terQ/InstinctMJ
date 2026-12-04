"""Blind AMP locomotion and recovery task for the canonical no-shoe G1."""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import mjlab.envs.mdp as mdp
import mjlab.terrains as terrain_gen
from mjlab.envs.mdp import dr
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  CurriculumTermCfg,
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
  MetricsTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainOutput
from mjlab.utils.noise import UniformNoiseCfg

import instinct_mj.envs.mdp as envs_mdp
import instinct_mj.tasks.locomotion.mdp as locomotion_mdp
from instinct_mj.assets.unitree_g1 import (
  G1_29DOF_TORSOBASE_POPSICLE_CFG,
  beyondmimic_g1_29dof_delayed_actuator_cfgs,
)


_DEFAULT_MOTION_DIR = os.path.abspath(
  os.path.join(os.path.dirname(__file__), "../../../../../../assets/motions/g1/blind_amp")
)
_MOTION_DIR = os.path.expanduser(
  os.environ.get("INSTINCT_MJ_G1_BLIND_AMP_DATASET_DIR", _DEFAULT_MOTION_DIR)
)

# Keep the teacher's action encoding identical to AMP_mjlab.  The no-shoe
# BeyondMimic actuator dynamics remain task-specific below.
AMP_G1_ACTION_SCALE = {
  ".*_elbow_joint": 0.43857731392336724,
  ".*_shoulder_pitch_joint": 0.43857731392336724,
  ".*_shoulder_roll_joint": 0.43857731392336724,
  ".*_shoulder_yaw_joint": 0.43857731392336724,
  ".*_wrist_roll_joint": 0.43857731392336724,
  ".*_hip_yaw_joint": 0.5475464629911068,
  "waist_yaw_joint": 0.5475464629911068,
  ".*_hip_pitch_joint": 0.35066146637882434,
  ".*_hip_roll_joint": 0.35066146637882434,
  ".*_knee_joint": 0.35066146637882434,
  ".*_wrist_pitch_joint": 0.2903252328080005,
  ".*_wrist_yaw_joint": 0.2903252328080005,
  "waist_pitch_joint": 0.43857731392336724,
  "waist_roll_joint": 0.43857731392336724,
  ".*_ankle_pitch_joint": 0.43857731392336724,
  ".*_ankle_roll_joint": 0.43857731392336724,
}


@dataclass(kw_only=True)
class DifficultyRandomUniformTerrainCfg(terrain_gen.HfRandomUniformTerrainCfg):
  """Random heightfield with relief increasing from 5 mm to 40 mm."""

  max_height_range: tuple[float, float] = (0.005, 0.04)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    max_height = self.max_height_range[0] + difficulty * (
      self.max_height_range[1] - self.max_height_range[0]
    )
    return terrain_gen.HfRandomUniformTerrainCfg.function(
      replace(self, noise_range=(0.0, max_height)), difficulty, spec, rng
    )


BLIND_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=2,
  curriculum=True,
  sub_terrains={
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.4),
    "random_rough": DifficultyRandomUniformTerrainCfg(
      proportion=0.6,
      noise_range=(0.0, 0.04),
      noise_step=0.005,
      max_height_range=(0.005, 0.04),
      border_width=0.25,
    ),
  },
  add_lights=True,
)


def blind_amp_observation_groups() -> dict[str, ObservationGroupCfg]:
  body_names = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")
  body_cfg = SceneEntityCfg("robot", body_names=body_names, preserve_order=True)
  anchor_cfg = SceneEntityCfg("robot", body_names=("torso_link",))
  amp_funcs = (("body_pos_b", envs_mdp.robot_body_pos_b), ("body_ori_b", envs_mdp.robot_body_ori_b), ("body_lin_vel_b", envs_mdp.robot_body_lin_vel_b), ("body_ang_vel_b", envs_mdp.robot_body_ang_vel_b))
  policy_terms = {name: ObservationTermCfg(func=func, params={"anchor_cfg": anchor_cfg, "body_cfg": body_cfg}, history_length=1, flatten_history_dim=True) for name, func in amp_funcs}
  return {
    "amp": ObservationGroupCfg(
      terms=copy.deepcopy(policy_terms), concatenate_terms=True, enable_corruption=False
    ),
  }


def instinct_g1_blind_amp_rough_no_shoe_env_cfg(
  *, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Build the stability-first blind rough teacher on the parkour robot contract."""
  from .flat_env_cfg import instinct_g1_locomotion_flat_env_cfg

  cfg = instinct_g1_locomotion_flat_env_cfg(play=play)
  cfg.scene.num_envs = 10 if play else 4096
  # Keep MJWarp's per-world EPA scratch allocation bounded.  The inherited
  # flat G1 config uses 500 CCD iterations, which is unnecessarily expensive
  # for this continuous rough terrain and can allocate several GB on startup.
  cfg.sim.mujoco.ccd_iterations = 50 if play else 64
  cfg.sim.nconmax = 64 if not play else 128
  cfg.sim.njmax = 300 if not play else 500
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.scene.entities["robot"] = copy.deepcopy(G1_29DOF_TORSOBASE_POPSICLE_CFG)
  cfg.scene.entities["robot"].articulation.actuators = copy.deepcopy(
    beyondmimic_g1_29dof_delayed_actuator_cfgs
  )
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = copy.deepcopy(BLIND_ROUGH_TERRAINS_CFG)
  cfg.scene.terrain.max_init_terrain_level = 1
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(
        mode="subtree",
        pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="torso_link", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="torso_link", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  action: JointPositionActionCfg = cfg.actions["joint_pos"]
  action.scale = copy.deepcopy(AMP_G1_ACTION_SCALE)

  inherited_command: UniformVelocityCommandCfg = cfg.commands["base_velocity"]
  cfg.commands["base_velocity"] = locomotion_mdp.BlindAmpVelocityCommandCfg(
    entity_name="robot",
    body_name="pelvis",
    resampling_time_range=(3.0, 8.0),
    debug_vis=inherited_command.debug_vis,
    heading_command=True,
    heading_control_stiffness=0.5,
    rel_standing_envs=0.05,
    rel_heading_envs=0.25,
    rel_world_envs=0.0,
    rel_forward_envs=0.0,
    init_velocity_prob=0.0,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-1.5, 3.0),
      lin_vel_y=(-1.0, 1.0),
      ang_vel_z=(-math.pi / 2, math.pi / 2),
      heading=(-math.pi / 2, math.pi / 2),
    ),
    viz=copy.deepcopy(inherited_command.viz),
  )

  cfg.observations["policy"] = ObservationGroupCfg(
    terms={
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.builtin_sensor,
        params={"sensor_name": "robot/imu_ang_vel"},
        noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
        history_length=4,
        flatten_history_dim=True,
      ),
      "projected_gravity": ObservationTermCfg(
        func=locomotion_mdp.blind_amp_body_projected_gravity,
        params={"body_cfg": SceneEntityCfg("robot", body_names=("pelvis",))},
        noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        history_length=4,
        flatten_history_dim=True,
      ),
      "velocity_commands": ObservationTermCfg(
        func=envs_mdp.generated_commands,
        params={"command_name": "base_velocity"},
        history_length=4,
        flatten_history_dim=True,
      ),
      "joint_pos": ObservationTermCfg(
        func=envs_mdp.joint_pos_rel,
        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        history_length=4,
        flatten_history_dim=True,
      ),
      "joint_vel": ObservationTermCfg(
        func=envs_mdp.joint_vel_rel,
        noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
        history_length=4,
        flatten_history_dim=True,
      ),
      "actions": ObservationTermCfg(
        func=envs_mdp.last_action,
        history_length=4,
        flatten_history_dim=True,
      ),
    },
    concatenate_terms=False,
    enable_corruption=True,
  )
  cfg.observations["critic"] = ObservationGroupCfg(
    terms={
      **copy.deepcopy(cfg.observations["policy"].terms),
      "base_lin_vel": ObservationTermCfg(
        func=envs_mdp.builtin_sensor,
        params={"sensor_name": "robot/imu_lin_vel"},
        history_length=4,
        flatten_history_dim=True,
      ),
      "body_pos_b": ObservationTermCfg(
        func=envs_mdp.robot_body_pos_b,
        params={
          "anchor_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
          "body_cfg": SceneEntityCfg(
            "robot",
            body_names=(
              "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
              "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
              "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
              "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
            ),
            preserve_order=True,
          ),
        },
        history_length=4,
        flatten_history_dim=True,
      ),
      "body_ori_b": ObservationTermCfg(
        func=envs_mdp.robot_body_ori_b,
        params={
          "anchor_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
          "body_cfg": SceneEntityCfg(
            "robot",
            body_names=(
              "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
              "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
              "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
              "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
            ),
            preserve_order=True,
          ),
        },
        history_length=4,
        flatten_history_dim=True,
      ),
    },
    concatenate_terms=False,
    enable_corruption=False,
  )
  cfg.observations.update(blind_amp_observation_groups())
  cfg.metrics = {
    "recovery_env_fraction": MetricsTermCfg(func=locomotion_mdp.recovery_env_fraction),
    "recovery_upright_fraction": MetricsTermCfg(func=locomotion_mdp.recovery_upright_fraction),
    "recovery_mean_delay_steps": MetricsTermCfg(func=locomotion_mdp.recovery_mean_delay_steps),
  }
  cfg.rewards = {
    "track_anchor_linear_velocity": RewardTermCfg(
      func=locomotion_mdp.blind_amp_track_linear_velocity,
      weight=1.15,
      params={"command_name": "base_velocity", "std": 1.0},
    ),
    "track_anchor_angular_velocity": RewardTermCfg(
      func=locomotion_mdp.blind_amp_track_angular_velocity,
      weight=1.0,
      params={"command_name": "base_velocity", "std": 3.14},
    ),
    "track_root_height": RewardTermCfg(
      func=locomotion_mdp.blind_amp_track_root_height,
      weight=1.0,
      params={
        "std": 0.3,
        "recovery_ratio": 3.5,
        "desired_height": 0.78,
        "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
      },
    ),
    "body_ang_vel_xy": RewardTermCfg(
      func=locomotion_mdp.blind_amp_body_ang_vel_xy,
      weight=0.5,
      params={
        "std": 3.14,
        "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
      },
    ),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02),
    "foot_slip": RewardTermCfg(
      func=locomotion_mdp.blind_amp_feet_slip,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "base_velocity",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      },
    ),
    "self_collisions": RewardTermCfg(
      func=velocity_mdp.self_collision_cost,
      weight=-0.1,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=locomotion_mdp.blind_amp_bad_body_orientation,
      params={
        "limit_angle": math.radians(70.0),
        "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
      },
    ),
    "bad_base_height": TerminationTermCfg(
      func=locomotion_mdp.blind_amp_body_height_below_minimum,
      params={
        "minimum_height": 0.5,
        "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
      },
    ),
    "nan_detection": TerminationTermCfg(func=mdp.nan_detection),
  }
  cfg.events = {
    "setup_blind_amp_recovery": EventTermCfg(
      func=locomotion_mdp.setup_blind_amp_recovery,
      mode="startup",
      params={
        "recovery_buffer_name": "recovery",
        "recovery_env_ratio": 0.4,
        "max_delay_steps": 250,
      },
    ),
    "reset_from_motion": EventTermCfg(
      func=locomotion_mdp.reset_robot_from_motion_data,
      mode="reset",
      params={
        "motion_dir": os.path.join(_MOTION_DIR, "WalkandRun"),
        "recovery_dir": os.path.join(_MOTION_DIR, "Recovery"),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={
        "velocity_range": {
          "x": (-1.0, 1.0),
          "y": (-0.5, 0.5),
          "z": (-0.4, 0.4),
          "roll": (-0.52, 0.52),
          "pitch": (-0.52, 0.52),
          "yaw": (-0.78, 0.78),
        }
      },
    ),
    "foot_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          geom_names=tuple(
            [f"left_foot{i}_collision" for i in range(1, 8)]
            + [f"right_foot{i}_collision" for i in range(1, 8)]
          ),
        ),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      func=dr.encoder_bias,
      mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "base_com": EventTermCfg(
      func=dr.body_com_offset,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)},
      },
    ),
  }
  cfg.curriculum = {}
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=locomotion_mdp.blind_amp_terrain_levels,
      params={
        "command_name": "base_velocity",
        "level_stages": [
          {"step": 0, "max_level": 1},
          {"step": 5000 * 24, "max_level": 3},
          {"step": 15000 * 24, "max_level": 5},
          {"step": 25000 * 24, "max_level": 7},
          {"step": 35000 * 24, "max_level": 9},
        ],
      },
    )
  else:
    cfg.events["push_robot"] = None
    cfg.events["setup_blind_amp_recovery"].params["recovery_env_ratio"] = 1.0
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    cfg.observations["policy"].enable_corruption = False
  cfg.run_name = "blind-amp-rough-noshoe"
  return cfg
