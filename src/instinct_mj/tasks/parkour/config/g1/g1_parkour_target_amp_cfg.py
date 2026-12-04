"""G1 parkour AMP task config factories.

Config is built via factory functions that return a fully-built
``ManagerBasedRlEnvCfg``.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    MetricsTermCfg,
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
)
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.terrains import FlatPatchSamplingCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.envs.mdp as envs_mdp
import instinct_mj.tasks.locomotion.mdp as locomotion_mdp
import instinct_mj.tasks.parkour.mdp as parkour_mdp
from instinct_mj.assets.unitree_g1 import (
    G1_MJCF_PATH,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf,
    beyondmimic_action_scale,
    beyondmimic_g1_29dof_delayed_actuator_cfgs,
    get_g1_spec,
)
from instinct_mj.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinct_mj.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from instinct_mj.motion_reference.utils import motion_interpolate_bilinear
from instinct_mj.monitors import MonitorTermCfg
from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from instinct_mj.sensors.volume_points import Grid3dPointsGeneratorCfg, VolumePointsCfg
from instinct_mj.tasks.parkour.config.parkour_env_cfg import (
    ROUGH_TERRAINS_CFG,
    ROUGH_TERRAINS_CFG_PLAY,
    _edit_parkour_scene_spec,
)
from instinct_mj.tasks.parkour.mdp.commands import PoseVelocityCommandCfg
from instinct_mj.terrains.height_field import (
    PerlinPlaneTerrainCfg,
    PerlinPyramidSlopedTerrainCfg,
)
from instinct_mj.terrains.primitive import BoxPlatformStepTerrainCfg, RoughBoxRandomSpreadTerrainCfg
from instinct_mj.terrains.terrain_importer_cfg import TerrainImporterCfg as InstinctTerrainImporterCfg
from instinct_mj.terrains.virtual_obstacle.edge_cylinder_cfg import GreedyconcatEdgeCylinderCfg
from instinct_mj.utils.noise import (
    CropAndResizeCfg,
    DepthNormalizationCfg,
    DepthOodNoiseCfg,
    DepthSkyArtifactNoiseCfg,
    DepthSteroNoiseCfg,
    GaussianBlurNoiseCfg,
)

__file_dir__ = os.path.dirname(os.path.realpath(__file__))
_BLIND_AMP_MOTION_DIR = os.path.abspath(
    os.path.join(__file_dir__, "../../../../../../assets/motions/g1/blind_amp")
)
# NOTE: Change this to your local parkour dataset root before training / play.
# Keep `filtered_motion_selection_filepath` under this directory unless you point it elsewhere.
# Example:
# export INSTINCT_MJ_PARKOUR_DATASET_DIR=~/your/path/to/parkour_motion_reference
_PARKOUR_DATASET_DIR = os.path.expanduser(
    os.environ.get(
        "INSTINCT_MJ_PARKOUR_DATASET_DIR",
        "/data/dataset/hiking-in-the-wild_Data&Model/data&model/parkour_motion_reference",
    )
)


# ---------------------------------------------------------------------------
# Motion reference configs
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class AmassMotionCfg(AmassMotionCfgBase):
    """Parkour AMASS motion buffer config."""

    # NOTE: Motion files are resolved from `_PARKOUR_DATASET_DIR`.
    path: str = _PARKOUR_DATASET_DIR
    retargetting_func: object | None = None
    # NOTE: If your filtered motion list uses another filename or location, update it here.
    filtered_motion_selection_filepath: str | None = os.path.join(
        _PARKOUR_DATASET_DIR, "parkour_motion_without_run.yaml"
    )
    motion_start_from_middle_range: list[float] = field(default_factory=lambda: [0.0, 0.9])
    motion_start_height_offset: float = 0.0
    ensure_link_below_zero_ground: bool = False
    buffer_device: str = "output_device"
    motion_interpolate_func: object = field(default_factory=lambda: motion_interpolate_bilinear)
    velocity_estimation_method: str = "frontward"


motion_reference_cfg = MotionReferenceManagerCfg(
    name="motion_reference",
    entity_name="robot",
    robot_model_path=G1_MJCF_PATH,
    link_of_interests=[
        "pelvis",
        "torso_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ],
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],
    symmetric_augmentation_joint_mapping=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping),
    symmetric_augmentation_joint_reverse_buf=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf),
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={"run_walk": AmassMotionCfg()},
    mp_split_method="Even",
)
# ---------------------------------------------------------------------------
# Shoe spec factory
# ---------------------------------------------------------------------------


def _parkour_g1_with_shoe_spec() -> mujoco.MjSpec:
    """Build MjSpec for the G1 robot with shoe mesh."""
    spec = mujoco.MjSpec.from_file(
        os.path.abspath(f"{__file_dir__}/../../mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml")
    )
    # Remove embedded per-robot lights to avoid localized over-bright spots.
    for body in spec.bodies:
        for light in tuple(body.lights):
            spec.delete(light)
    return spec


# ---------------------------------------------------------------------------
# G1-specific actuator setup
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Base parkour env builder
# ---------------------------------------------------------------------------


def instinct_g1_parkour_amp_env_cfg(
    *,
    play: bool = False,
    shoe: bool = True,
    no_shoe_task_overrides: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the base G1 parkour AMP environment configuration.

    Args:
      play: If True, apply play-mode overrides (fewer envs, relaxed
        termination, etc.).
      shoe: If True, apply shoe-specific adjustments (default is True).
      no_shoe_task_overrides: If True, apply the no-shoe task distribution
        and reward settings while retaining the selected robot geometry.

    Returns:
      A ``ManagerBasedRlEnvCfg`` instance with parkour settings applied.
    """
    cfg = unitree_g1_flat_tracking_env_cfg(play=play, has_state_estimation=True)
    cfg.monitors = {}
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.entity_name = None
    cfg.viewer.body_name = None
    cfg.scene.entities["robot"].init_state.pos = (0.0, 0.0, 0.9)

    # Basic settings
    cfg.scene.num_envs = 4096
    cfg.scene.env_spacing = 2.5
    cfg.episode_length_s = 20.0
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 700
    cfg.sim.mujoco.iterations = 10
    cfg.sim.mujoco.ls_iterations = 20
    cfg.sim.mujoco.ccd_iterations = 128
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.articulation.actuators = copy.deepcopy(beyondmimic_g1_29dof_delayed_actuator_cfgs)
    joint_pos_action: JointPositionActionCfg = cfg.actions["joint_pos"]
    joint_pos_action.scale = copy.deepcopy(beyondmimic_action_scale)
    # Terrain
    terrain_gen = copy.deepcopy(ROUGH_TERRAINS_CFG_PLAY if play else ROUGH_TERRAINS_CFG)
    edge_obstacle_cfg = GreedyconcatEdgeCylinderCfg(
        cylinder_radius=0.05,
        min_points=2,
        component_workers=0,
        merge_collinear_gap=0.09,
        merge_collinear_angle_threshold=30.0,
        merge_collinear_line_distance=0.04,
    )
    cfg.scene.terrain = InstinctTerrainImporterCfg(
        terrain_type="hacked_generator",
        terrain_generator=copy.deepcopy(terrain_gen),
        max_init_terrain_level=5,
        virtual_obstacle_source="heightfield",
        virtual_obstacle_hfield_height_threshold=0.04,
        collision_debug_vis=True,
        collision_debug_rgba=(0.62, 0.2, 0.9, 0.35),
        virtual_obstacles={
            "edges": edge_obstacle_cfg,
        },
    )
    # Scene visual style
    cfg.scene.spec_fn = _edit_parkour_scene_spec
    # Scene sensors
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="contact_forces",
            primary=ContactMatch(
                mode="body",
                pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
                entity="robot",
            ),
            fields=("found", "force"),
            reduce="netforce",
            track_air_time=True,
            history_length=3,
        ),
        ContactSensorCfg(
            name="torso_contact_forces",
            primary=ContactMatch(mode="body", pattern="torso_link", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            track_air_time=False,
            history_length=3,
        ),
        ContactSensorCfg(
            name="undesired_contact_forces",
            primary=ContactMatch(
                mode="body",
                pattern=".*",
                entity="robot",
                exclude=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            fields=("found", "force"),
            reduce="netforce",
            track_air_time=False,
            history_length=3,
        ),
        VolumePointsCfg(
            name="leg_volume_points",
            entity_name="robot",
            body_names=".*_ankle_roll_link",
            points_generator=Grid3dPointsGeneratorCfg(
                x_min=-0.025,
                x_max=0.12,
                x_num=10,
                y_min=-0.03,
                y_max=0.03,
                y_num=5,
                z_min=-0.04,
                z_max=0.0,
                z_num=2,
            ),
            debug_vis=False,
        ),
        RayCastSensorCfg(
            name="left_height_scanner",
            frame=ObjRef(type="body", name="left_ankle_roll_link", entity="robot"),
            pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
            ray_alignment="yaw",
            max_distance=10.0,
            debug_vis=False,
        ),
        RayCastSensorCfg(
            name="right_height_scanner",
            frame=ObjRef(type="body", name="right_ankle_roll_link", entity="robot"),
            pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
            ray_alignment="yaw",
            max_distance=10.0,
            debug_vis=False,
        ),
        NoisyGroupedRayCasterCameraCfg(
            name="camera",
            frame=ObjRef(type="body", name="torso_link", entity="robot"),
            pattern=PinholeCameraPatternCfg(
                width=64,
                height=36,
                fovy=58.29,
            ),
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(89.51) / 2.0),
            vertical_aperture=2 * math.tan(math.radians(58.29) / 2.0),
            ray_alignment="yaw",
            offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                # G1 Robot head camera nominal pose
                pos=(
                    0.0487988662332928,
                    0.01,
                    0.4378029937970051,
                ),
                rot=(
                    0.9135367613482678,
                    0.004363309284746571,
                    0.4067366430758002,
                    0.0,
                ),
                convention="world",
            ),
            data_types=["distance_to_image_plane"],
            depth_clipping_behavior="max",
            noise_pipeline={
                "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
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
                "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
                "depth_normalization": DepthNormalizationCfg(
                    depth_range=(0.0, 2.5),
                    normalize=True,
                    output_range=(0.0, 1.0),
                ),
                "ood": DepthOodNoiseCfg(
                    probability=0.004,
                    noise_mean=0.5,
                    noise_std=0.25,
                    clip_range=(0.0, 1.0),
                ),
            },
            data_histories={"distance_to_image_plane_noised": 37},
            min_distance=0.1,
            max_distance=2.5,
            debug_vis=False,
        ),
    )
    motion_reference_sensor_cfg = copy.deepcopy(motion_reference_cfg)
    existing_sensors = tuple(
        sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name != motion_reference_sensor_cfg.name
    )
    cfg.scene.sensors = existing_sensors + (motion_reference_sensor_cfg,)

    # MDP settings
    cfg.commands = {
        "base_velocity": PoseVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(8.0, 12.0),
            debug_vis=False,
            velocity_control_stiffness=2.0,
            heading_control_stiffness=2.0,
            rel_standing_envs=0.15,
            ranges=PoseVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-1.0, 1.0),
            ),
            random_velocity_terrain=["perlin_rough_stand"],
            velocity_ranges={
                "perlin_rough": {"lin_vel_x": (0.45, 1.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "perlin_rough_stand": {"lin_vel_x": (0.0, 0.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
                "square_gaps": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_high": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_inv": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_inv_high": {
                    "lin_vel_x": (0.45, 0.8),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
                "boxes": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "dense_boxes": {"lin_vel_x": (0.45, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "hf_pyramid_slope_inv": {
                    "lin_vel_x": (0.45, 0.8),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
            },
            only_positive_lin_vel_x=True,
            lin_vel_threshold=0.0,
            ang_vel_threshold=0.0,
            target_dis_threshold=0.4,
        ),
    }
    policy_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        ),
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
            history_length=8,
            flatten_history_dim=True,
        ),
        "velocity_commands": ObservationTermCfg(
            func=envs_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=8,
            flatten_history_dim=True,
            noise=None,
        ),
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
            history_length=8,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
            scale=0.05,
            history_length=8,
            flatten_history_dim=True,
        ),
        "actions": ObservationTermCfg(
            func=envs_mdp.last_action,
            history_length=8,
            flatten_history_dim=True,
        ),
        "depth_image": ObservationTermCfg(
            func=envs_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        ),
    }
    critic_terms = {
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel,
            history_length=8,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        ),
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            history_length=8,
            flatten_history_dim=True,
        ),
        "velocity_commands": ObservationTermCfg(
            func=envs_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=8,
            flatten_history_dim=True,
            noise=None,
        ),
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            history_length=8,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            scale=0.05,
            history_length=8,
            flatten_history_dim=True,
        ),
        "actions": ObservationTermCfg(
            func=envs_mdp.last_action,
            history_length=8,
            flatten_history_dim=True,
        ),
        "depth_image": ObservationTermCfg(
            func=envs_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        ),
    }
    cfg.observations["policy"] = ObservationGroupCfg(
        terms=policy_terms,
        concatenate_terms=False,
        enable_corruption=True,
    )
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )
    cfg.observations.pop("actor", None)

    amp_policy_terms = {
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            params={"asset_cfg": SceneEntityCfg("robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                )
            },
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                )
            },
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    amp_reference_terms = {
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel_reference_as_state,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel_reference_as_state,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    cfg.observations["amp_policy"] = ObservationGroupCfg(
        terms=amp_policy_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )
    cfg.observations["amp_reference"] = ObservationGroupCfg(
        terms=amp_reference_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )

    cfg.rewards = {
        # ---------- Task rewards ----------
        "track_lin_vel_xy_exp": RewardTermCfg(
            func=parkour_mdp.track_lin_vel_xy_exp,
            weight=2.0,
            params={"command_name": "base_velocity", "std": 0.5},
        ),
        "track_ang_vel_z_exp": RewardTermCfg(
            func=parkour_mdp.track_ang_vel_z_exp,
            weight=2.0,
            params={"command_name": "base_velocity", "std": 0.5},
        ),
        "heading_error": RewardTermCfg(
            func=parkour_mdp.heading_error,
            weight=-1.0,
            params={"command_name": "base_velocity"},
        ),
        "dont_wait": RewardTermCfg(
            func=parkour_mdp.dont_wait,
            weight=-1.0,
            params={"command_name": "base_velocity"},
        ),
        "is_alive": RewardTermCfg(func=envs_mdp.is_alive, weight=3.0),
        "stand_still": RewardTermCfg(
            func=parkour_mdp.stand_still,
            weight=-0.5,
            params={"command_name": "base_velocity", "offset": 1.0},
        ),
        # ---------- Regularization rewards ----------
        "volume_points_penetration": RewardTermCfg(
            func=parkour_mdp.volume_points_penetration,
            weight=-4.0,
            params={"sensor_name": "leg_volume_points"},
        ),
        "feet_air_time": RewardTermCfg(
            func=parkour_mdp.feet_air_time,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "sensor_name": "contact_forces",
                "vel_threshold": 0.15,
            },
        ),
        "feet_slide": RewardTermCfg(
            func=parkour_mdp.feet_slide,
            weight=-0.4,
            params={
                "sensor_name": "contact_forces",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "threshold": 1.0,
            },
        ),
        "foot_stumble": RewardTermCfg(
            func=parkour_mdp.foot_stumble,
            weight=0.0,
            params={
                "sensor_name": "contact_forces",
                "horizontal_to_vertical_ratio": 2.5,
                "min_vertical_force": 1.0,
            },
        ),
        "joint_deviation_hip": RewardTermCfg(
            func=parkour_mdp.joint_deviation_square,
            weight=-0.5,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_hip_yaw_joint", ".*_hip_roll_joint"),
                )
            },
        ),
        "ang_vel_xy_l2": RewardTermCfg(func=parkour_mdp.ang_vel_xy_l2, weight=-0.05),
        "dof_torques_l2": RewardTermCfg(
            func=parkour_mdp.joint_torques_l2,
            weight=-1.5e-7,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
                )
            },
        ),
        "dof_acc_l2": RewardTermCfg(
            func=envs_mdp.joint_acc_l2,
            weight=-1.25e-7,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "dof_vel_l2": RewardTermCfg(
            func=envs_mdp.joint_vel_l2,
            weight=-1e-4,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.005),
        "flat_orientation_l2": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=-3.0),
        "pelvis_orientation_l2": RewardTermCfg(
            func=parkour_mdp.link_orientation,
            weight=-3.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},
        ),
        "feet_flat_ori": RewardTermCfg(
            func=parkour_mdp.feet_orientation_contact,
            weight=-0.8,
            params={
                "sensor_name": "contact_forces",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
            },
        ),
        "feet_at_plane": RewardTermCfg(
            func=parkour_mdp.feet_at_plane,
            weight=-0.35,
            params={
                "contact_sensor_name": "contact_forces",
                "left_height_scanner_name": "left_height_scanner",
                "right_height_scanner_name": "right_height_scanner",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "height_offset": 0.035,
            },
        ),
        "feet_near_edge": RewardTermCfg(
            func=parkour_mdp.feet_near_edge,
            weight=-0.2,
            params={
                "contact_sensor_name": "contact_forces",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "edge_obstacle_name": "edges",
                "edge_distance_threshold": 0.12,
                "foot_points_local": (
                    (-0.025, 0.0, -0.04),
                    (0.04, 0.0, -0.04),
                    (0.12, 0.0, -0.04),
                ),
                "foot_point_edge_margins": (0.05, 0.12, 0.05),
            },
        ),
        "swing_over_clearance": RewardTermCfg(
            func=parkour_mdp.swing_over_clearance,
            weight=0.0,
            params={
                "contact_sensor_name": "contact_forces",
                "left_height_scanner_name": "left_height_scanner",
                "right_height_scanner_name": "right_height_scanner",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "height_offset": 0.035,
                "max_clearance": 0.18,
            },
        ),
        "swing_min_clearance": RewardTermCfg(
            func=parkour_mdp.swing_min_clearance,
            weight=-0.15,
            params={
                "contact_sensor_name": "contact_forces",
                "left_height_scanner_name": "left_height_scanner",
                "right_height_scanner_name": "right_height_scanner",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "height_offset": 0.035,
                "min_clearance": 0.06,
                "obstacle_height_threshold": 0.03,
                "command_name": "base_velocity",
            },
        ),
        "feet_close_xy": RewardTermCfg(
            func=parkour_mdp.feet_close_xy_gauss,
            weight=0.4,
            params={
                "threshold": 0.12,
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                ),
                "std": math.sqrt(0.05),
            },
        ),
        "energy": RewardTermCfg(
            func=parkour_mdp.motors_power_square,
            weight=-5e-5,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
                ),
                "normalize_by_stiffness": True,
            },
        ),
        "freeze_upper_body": RewardTermCfg(
            func=parkour_mdp.joint_deviation_l1,
            weight=-0.004,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_shoulder_.*", ".*_elbow_.*", ".*_wrist.*", "waist_.*"),
                )
            },
        ),
        # ---------- Safety rewards ----------
        "dof_pos_limits": RewardTermCfg(
            func=envs_mdp.joint_pos_limits,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "torque_limits": RewardTermCfg(
            func=parkour_mdp.applied_torque_limits_by_ratio,
            weight=-0.01,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "limit_ratio": 0.8,
            },
        ),
        "undesired_contacts": RewardTermCfg(
            func=parkour_mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_name": "undesired_contact_forces", "threshold": 1.0},
        ),
    }
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=parkour_mdp.tracking_exp_vel,
            params={
                "lin_vel_threshold": (0.3, 0.6),
                "ang_vel_threshold": (0.0, 0.0),
            },
        ),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "terrain_out_bound": TerminationTermCfg(
            func=envs_mdp.terrain_out_of_bounds,
            time_out=True,
            params={"distance_buffer": 2.0},
        ),
        "base_contact": TerminationTermCfg(
            func=parkour_mdp.illegal_contact,
            params={"sensor_name": "torso_contact_forces", "threshold": 1.0},
        ),
        "bad_orientation": TerminationTermCfg(
            func=envs_mdp.bad_orientation,
            params={"limit_angle": 1.0},
        ),
        "root_height": TerminationTermCfg(
            func=parkour_mdp.root_height_below_env_origin_minimum,
            params={"minimum_height": 0.5},
        ),
        "dataset_exhausted": TerminationTermCfg(
            func=envs_mdp.dataset_exhausted,
            time_out=True,
            params={
                "reference_cfg": SceneEntityCfg(name="motion_reference"),
                "print_reason": False,
                "reset_without_notice": True,
            },
        ),
    }
    cfg.events = {
        "physics_material": EventTermCfg(
            func=parkour_mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=".*"),
                "static_friction_range": (0.3, 1.6),
                "dynamic_friction_range": (0.3, 1.6),
                "make_consistent": True,
            },
        ),
        # reset
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
                "velocity_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.2, 0.2),
                    "z": (-0.2, 0.2),
                    "roll": (-0.2, 0.2),
                    "pitch": (-0.2, 0.2),
                    "yaw": (-0.2, 0.2),
                },
            },
        ),
        "register_virtual_obstacles": EventTermCfg(
            func=envs_mdp.register_virtual_obstacle_to_sensor,
            mode="startup",
            params={
                "sensor_cfgs": SceneEntityCfg("leg_volume_points"),
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.15, 0.15),
                "velocity_range": (0.0, 0.0),
            },
        ),
        "random_camera_offsets": EventTermCfg(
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
        ),
    }

    if shoe:
        # Replace robot spec with shoe variant
        robot_cfg_with_shoe = copy.deepcopy(cfg.scene.entities["robot"])
        robot_cfg_with_shoe.spec_fn = _parkour_g1_with_shoe_spec
        # Keep the URDF-authored collision setup as-is.
        # Even though shoe foot collision geoms now carry explicit names, we still
        # avoid reapplying asset-zoo collision overrides for parity.
        robot_cfg_with_shoe.collisions = tuple()
        cfg.scene.entities["robot"] = robot_cfg_with_shoe

        # Adjust leg volume points z-range for shoes
        leg_volume_points = next(
            sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "leg_volume_points"
        )
        leg_volume_points.points_generator.z_min = -0.063
        leg_volume_points.points_generator.z_max = -0.023

        cfg.rewards["feet_at_plane"].params["height_offset"] = 0.058
        cfg.rewards["feet_near_edge"].params["foot_points_local"] = (
            (-0.025, 0.0, -0.058),
            (0.04, 0.0, -0.058),
            (0.12, 0.0, -0.058),
        )
        cfg.rewards["feet_near_edge"].params["foot_point_edge_margins"] = (0.03, 0.06, 0.03)
        cfg.rewards["swing_over_clearance"].params["height_offset"] = 0.058
        cfg.rewards["swing_min_clearance"].params["height_offset"] = 0.058
    else:
        # Keep the no-shoe environment and AMP reference on the same local G1 XML.
        # The local model retains the original foot collision capsules and removes
        # only the additional shoe geometry.
        robot_cfg_without_shoe = copy.deepcopy(cfg.scene.entities["robot"])
        robot_cfg_without_shoe.spec_fn = get_g1_spec
        robot_cfg_without_shoe.collisions = tuple()
        cfg.scene.entities["robot"] = robot_cfg_without_shoe

    if not shoe or no_shoe_task_overrides:
        # Apply the no-shoe task distribution independently of robot geometry.
        terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
        terrain_sub_terrains.pop("dense_boxes", None)
        cfg.commands["base_velocity"].velocity_ranges.pop("dense_boxes", None)
        terrain_sub_terrains["perlin_rough"].proportion = 0.20
        terrain_sub_terrains["perlin_rough_stand"].proportion = 0.10
        terrain_sub_terrains["pyramid_stairs"].proportion = 0.15
        terrain_sub_terrains["pyramid_stairs_high"].proportion = 0.05
        terrain_sub_terrains["pyramid_stairs_inv"].proportion = 0.15
        terrain_sub_terrains["pyramid_stairs_inv_high"].proportion = 0.05

        # random width
        # terrain_sub_terrains["pyramid_stairs"].step_width = (0.30, 0.35)
        # terrain_sub_terrains["pyramid_stairs_inv"].step_width = (0.30, 0.35)
        
        # fixed width
        terrain_sub_terrains["pyramid_stairs"].step_width = 0.35
        terrain_sub_terrains["pyramid_stairs_inv"].step_width = 0.35
        
        # lower height
        terrain_sub_terrains["pyramid_stairs"].step_height_range = (0.05, 0.23)
        terrain_sub_terrains["pyramid_stairs_inv"].step_height_range = (0.05, 0.23)
        
        
        cfg.rewards["feet_air_time"].weight = 0.2
        cfg.rewards["feet_slide"].weight = -0.8
        cfg.rewards["foot_stumble"].weight = -1.0
        cfg.rewards["feet_near_edge"].params["foot_point_edge_margins"] = (0.03, 0.06, 0.03)
        cfg.rewards["swing_min_clearance"].weight = 0.0
        cfg.rewards["feet_close_xy"].params["threshold"] = 0.14
        cfg.rewards["feet_close_xy"].params["signed_distance"] = True

    if play:
        cfg.scene.num_envs = 10
        cfg.scene.env_spacing = 2.5
        cfg.episode_length_s = 10.0

        # Keep one play column for each ordinary and high stair direction.
        # The training proportions remain unchanged; only the visualization
        # terrain layout is rebalanced after the no-shoe overrides above.
        terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
        if "pyramid_stairs" in terrain_sub_terrains and "pyramid_stairs_high" in terrain_sub_terrains:
            terrain_sub_terrains["pyramid_stairs"].proportion = 0.10
            terrain_sub_terrains["pyramid_stairs_high"].proportion = 0.10
        if "pyramid_stairs_inv" in terrain_sub_terrains and "pyramid_stairs_inv_high" in terrain_sub_terrains:
            terrain_sub_terrains["pyramid_stairs_inv"].proportion = 0.10
            terrain_sub_terrains["pyramid_stairs_inv_high"].proportion = 0.10

        # spawn the robot randomly in the grid (instead of their terrain levels)
        # reduce the number of terrains to save memory
        cfg.scene.terrain.terrain_generator.num_rows = 4
        cfg.scene.terrain.terrain_generator.num_cols = 10

        leg_volume_points_sensor = next(
            sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "leg_volume_points"
        )
        leg_volume_points_sensor.debug_vis = True

        cfg.scene.terrain.collision_debug_vis = False
        cfg.commands["base_velocity"].debug_vis = True
        cfg.commands["base_velocity"].patch_vis = False
        cfg.terminations["root_height"] = None
        cfg.events["physics_material"] = None
        cfg.events["random_camera_offsets"] = None
        cfg.events["reset_robot_joints"].params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
    return cfg


# ---------------------------------------------------------------------------
# Public factory functions
# ---------------------------------------------------------------------------


def instinct_g1_parkour_amp_final_cfg(
    *,
    play: bool = False,
    shoe: bool = True,
    no_shoe_task_overrides: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create the final G1 parkour AMP env configuration.

    Args:
      play: If True, apply play-mode overrides (fewer envs, relaxed
        termination, etc.).
      shoe: If True, apply shoe-specific adjustments (default is True,
        matching the original ``G1ParkourEnvCfg``).
      no_shoe_task_overrides: If True, apply the no-shoe task distribution
        and reward settings while retaining the selected robot geometry.

    Returns:
      A fully-built ``ManagerBasedRlEnvCfg`` instance.
    """
    # Build base parkour config (already includes play overrides if requested)
    cfg = instinct_g1_parkour_amp_env_cfg(
        play=play,
        shoe=shoe,
        no_shoe_task_overrides=no_shoe_task_overrides,
    )

    # Apply play-mode viewer overrides
    if play:
        cfg.viewer = ViewerConfig(
            lookat=(0.0, 0.75, 0.0),
            distance=4.123105625617661,
            elevation=-14.036243467926479,
            azimuth=180.0,
            origin_type=ViewerConfig.OriginType.WORLD,
            entity_name=None,
        )
        cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        cfg.viewer.entity_name = None
        cfg.viewer.body_name = None

    return cfg


def instinct_g1_parkour_amp_no_shoe_cfg(
    *, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """Create the base no-shoe task with the validated upstairs gait shaping."""
    cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=False)

    terrain_cfg = ROUGH_TERRAINS_CFG_PLAY if play else ROUGH_TERRAINS_CFG
    cfg.scene.terrain.terrain_generator.sub_terrains = copy.deepcopy(terrain_cfg.sub_terrains)
    cfg.scene.terrain.terrain_generator.sub_terrain_horizontal_scales["hf_pyramid_slope"] = 0.1
    terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    square_gaps = terrain_sub_terrains["square_gaps"]
    stairs = terrain_sub_terrains["pyramid_stairs"]
    high_stairs = terrain_sub_terrains["pyramid_stairs_high"]
    stairs_inv = terrain_sub_terrains["pyramid_stairs_inv"]
    high_stairs_inv = terrain_sub_terrains["pyramid_stairs_inv_high"]
    boxes = terrain_sub_terrains["boxes"]
    terrain_sub_terrains.pop("dense_boxes")
    down_slope = terrain_sub_terrains["hf_pyramid_slope_inv"]
    mild_roughness = PerlinPlaneTerrainCfg(
        noise_scale=0.015,
        noise_frequency=20,
        fractal_octaves=2,
        fractal_lacunarity=2.0,
        fractal_gain=0.25,
        centering=True,
    )

    terrain_sub_terrains["perlin_rough"].proportion = 0.05
    terrain_sub_terrains["perlin_rough_stand"].proportion = 0.05
    square_gaps.proportion = 0.10
    square_gaps.gap_distance_range = (0.10, 0.70)
    stairs.proportion = 0.15
    stairs.step_width = (0.27, 0.33)
    high_stairs.proportion = 0.05
    stairs_inv.proportion = 0.15
    stairs_inv.step_width = (0.27, 0.33)
    high_stairs_inv.proportion = 0.05
    terrain_sub_terrains["boxes"] = RoughBoxRandomSpreadTerrainCfg(
        proportion=0.10,
        num_boxes=boxes.num_boxes,
        box_width_range=boxes.box_width_range,
        box_length_range=boxes.box_length_range,
        box_height_range=boxes.box_height_range,
        box_yaw_range=boxes.box_yaw_range,
        add_floor=boxes.add_floor,
        platform_width=boxes.platform_width,
        border_width=boxes.border_width,
        surface_pitch_range=(-0.01, 0.01),
        ground_pitch_range=(-0.002, 0.002),
        flat_patch_sampling=copy.deepcopy(boxes.flat_patch_sampling),
    )
    terrain_sub_terrains["step"] = BoxPlatformStepTerrainCfg(
        proportion=0.10,
        step_height_range=high_stairs.step_height_range,
        platform_length_range=(0.4, 0.8),
        platform_start_offset_range=(0.5, 1.2),
        surface_pitch_range=(-0.01, 0.01),
        ground_pitch_range=(-0.002, 0.002),
        border_width=1.0,
        flat_patch_sampling={
            "target": FlatPatchSamplingCfg(
                num_patches=50,
                patch_radius=[0.05, 0.10, 0.15, 0.20],
                max_height_diff=0.05,
                x_range=(3.7, 3.7),
                y_range=(0.0, 0.0),
            ),
        },
    )
    terrain_sub_terrains["hf_pyramid_slope"] = PerlinPyramidSlopedTerrainCfg(
        proportion=0.10,
        slope_range=down_slope.slope_range,
        platform_width=down_slope.platform_width,
        border_width=down_slope.border_width,
        wall_prob=copy.deepcopy(down_slope.wall_prob),
        wall_height=down_slope.wall_height,
        wall_thickness=down_slope.wall_thickness,
        perlin_cfg=copy.deepcopy(mild_roughness),
        flat_patch_sampling=copy.deepcopy(down_slope.flat_patch_sampling),
    )
    down_slope.proportion = 0.10
    down_slope.perlin_cfg = copy.deepcopy(mild_roughness)
    velocity_ranges = cfg.commands["base_velocity"].velocity_ranges
    velocity_ranges.pop("dense_boxes", None)
    velocity_ranges["step"] = copy.deepcopy(velocity_ranges["boxes"])
    velocity_ranges["hf_pyramid_slope"] = copy.deepcopy(velocity_ranges["hf_pyramid_slope_inv"])
    for terrain_name in cfg.commands["base_velocity"].random_velocity_terrain or ():
        random_velocity_terrain = terrain_sub_terrains[terrain_name]
        if hasattr(random_velocity_terrain, "wall_prob"):
            random_velocity_terrain.wall_prob = [0.0, 0.0, 0.0, 0.0]

    if play:
        num_terrain_types = len(terrain_sub_terrains)
        for terrain_cfg in terrain_sub_terrains.values():
            terrain_cfg.proportion = 1.0 / num_terrain_types
        num_difficulty_levels = 5
        cfg.scene.num_envs = num_terrain_types * num_difficulty_levels
        cfg.scene.terrain.terrain_generator.num_rows = num_difficulty_levels
        cfg.scene.terrain.terrain_generator.num_cols = num_terrain_types

    cfg.rewards["dont_wait"].weight = -0.5
    cfg.rewards["stand_still"].weight = -0.3
    cfg.rewards["stand_still"].params["offset"] = 4.0
    cfg.rewards["feet_flat_ori"].weight = -0.6
    cfg.rewards["feet_at_plane"].weight = -0.5
    cfg.rewards["feet_near_edge"].weight = 0.0
    cfg.rewards["volume_points_penetration"].weight = 0.0
    cfg.rewards["swing_over_clearance"].weight = 0.0
    cfg.rewards["swing_over_clearance"].params["max_clearance"] = 0.25
    cfg.rewards.pop("swing_min_clearance", None)
    cfg.rewards["feet_close_xy"].params["threshold"] = 0.12
    cfg.rewards["feet_close_xy"].params.pop("signed_distance", None)
    cfg.rewards["upstairs_one_step_progress"] = RewardTermCfg(
        func=parkour_mdp.touchdown_stride_progress,
        weight=1.0,
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            "terrain_names": ("pyramid_stairs",),
            "command_threshold": 0.3,
            "min_stride": 0.20,
            "target_stride": 0.27,
            "plateau_max_stride": 0.38,
            "max_stride": 0.45,
            "min_height_change": 0.03,
            "same_step_penalty": 0.25,
        },
    )
    cfg.terminations["gap_ankle_below_ground"] = TerminationTermCfg(
        func=parkour_mdp.gap_ankle_below_ground,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
        },
    )
    return cfg


def instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg(
    *, play: bool = False, stair_contact_rewards: bool = True
) -> ManagerBasedRlEnvCfg:
    """Train no-shoe stair locomotion before gradually enabling mild safety penalties."""
    cfg = instinct_g1_parkour_amp_no_shoe_cfg(play=play)
    cfg.rewards.pop("upstairs_one_step_progress", None)
    cfg.rewards.pop("downstairs_one_step_progress", None)

    cfg.rewards["swing_min_clearance"] = RewardTermCfg(
        func=parkour_mdp.swing_min_clearance,
        weight=0.0 if stair_contact_rewards else -0.2,
        params={
            "contact_sensor_name": "contact_forces",
            "left_height_scanner_name": "left_height_scanner",
            "right_height_scanner_name": "right_height_scanner",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            "height_offset": 0.035,
            "min_clearance": 0.08,
            "obstacle_height_threshold": 0.03,
            "command_name": "base_velocity",
            "command_threshold": 0.3,
        },
    )

    stair_terrain_names = ("pyramid_stairs", "pyramid_stairs_inv")
    curriculum_start, curriculum_end = (8_000, 18_000) if stair_contact_rewards else (4_000, 12_000)
    cfg.rewards["feet_near_edge"].weight = -0.1 if stair_contact_rewards else -0.2
    cfg.rewards["volume_points_penetration"].weight = -1.0 if stair_contact_rewards else -2.0
    for reward_name in ("feet_near_edge", "volume_points_penetration"):
        cfg.rewards[reward_name].params.update(
            {
                "curriculum_start_step": curriculum_start * 24,
                "curriculum_end_step": curriculum_end * 24,
                "curriculum_command_name": "base_velocity",
                "curriculum_terrain_names": stair_terrain_names,
                "terrain_weight_scales": {"pyramid_stairs_inv": 2.0},
            }
        )

    if stair_contact_rewards:
        stair_sensor_name = "stair_foot_contacts"
        cfg.scene.sensors = (
            *cfg.scene.sensors,
            ContactSensorCfg(
                name=stair_sensor_name,
                primary=ContactMatch(
                    mode="body",
                    pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
                    entity="robot",
                ),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force", "pos", "normal"),
                reduce="maxforce",
                num_slots=12,
            ),
        )
        for reward_name in ("foot_stumble", "feet_near_edge"):
            cfg.rewards[reward_name].params.update(
                {
                    "stair_contact_sensor_name": stair_sensor_name,
                    "stair_terrain_names": stair_terrain_names,
                }
            )
    # Use a 25-degree maximum grade for both slope terrains.
    for terrain_name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
        cfg.scene.terrain.terrain_generator.sub_terrains[terrain_name].slope_range = (
            0.0, math.tan(math.radians(25.0))
        )
    cfg.rewards["feet_flat_ori"].params.update(
        {
            "surface_normal_terrain_names": ("hf_pyramid_slope", "hf_pyramid_slope_inv"),
            "height_sensor_names": ("left_height_scanner", "right_height_scanner"),
            "command_name": "base_velocity",
        }
    )
    cfg.rewards["stand_still"].params.update(
        {
            "joint_velocity_scale": 2.0,
            "feet_airborne_scale": 2.0,
            "sensor_name": "contact_forces",
            "zero_command_threshold": 0.02,
            "upright_threshold": 0.9,
            "airborne_time_threshold": 0.08,
        }
    )
    return cfg


def instinct_g1_parkour_amp_shoe_edge_curriculum_cfg(
    *, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """Use the edge curriculum with shoe geometry and slope-aware foot alignment."""
    cfg = instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg(play=play, stair_contact_rewards=False)

    robot_cfg_with_shoe = copy.deepcopy(cfg.scene.entities["robot"])
    robot_cfg_with_shoe.spec_fn = _parkour_g1_with_shoe_spec
    robot_cfg_with_shoe.collisions = tuple()
    cfg.scene.entities["robot"] = robot_cfg_with_shoe

    leg_volume_points = next(
        sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "leg_volume_points"
    )
    # Extend the existing grid towards the shoe heel without adding sample points.
    leg_volume_points.points_generator.x_min = -0.06
    leg_volume_points.points_generator.z_min = -0.063
    leg_volume_points.points_generator.z_max = -0.023

    cfg.rewards["feet_at_plane"].params["height_offset"] = 0.058
    cfg.rewards["feet_near_edge"].params["foot_points_local"] = (
        (-0.025, 0.0, -0.058),
        (0.04, 0.0, -0.058),
        (0.12, 0.0, -0.058),
    )
    return cfg


def instinct_g1_parkour_amp_shoe_original_cfg(
    *, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """Shoe task derived from commit 4618736 with upstairs gait ablations."""
    cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=True)

    terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    terrain_sub_terrains["pyramid_stairs"].step_width = 0.35
    terrain_sub_terrains["pyramid_stairs_inv"].step_width = 0.35

    cfg.rewards["dont_wait"].weight = -0.5
    cfg.rewards["stand_still"].weight = -0.3
    cfg.rewards["stand_still"].params["offset"] = 4.0
    cfg.rewards["feet_air_time"].weight = 0.2
    cfg.rewards["feet_slide"].weight = -0.8
    cfg.rewards["foot_stumble"].weight = -1.0
    cfg.rewards["feet_flat_ori"].weight = -0.6
    cfg.rewards["feet_at_plane"].weight = -0.5
    cfg.rewards["feet_near_edge"].weight = 0.0
    cfg.rewards["feet_near_edge"].params["foot_point_edge_margins"] = (0.05, 0.12, 0.05)
    cfg.rewards["volume_points_penetration"].weight = 0.0
    cfg.rewards["swing_over_clearance"].weight = 0.0
    cfg.rewards["swing_over_clearance"].params["max_clearance"] = 0.25
    cfg.rewards.pop("swing_min_clearance", None)
    cfg.rewards["upstairs_one_step_progress"] = RewardTermCfg(
        func=parkour_mdp.touchdown_stride_progress,
        weight=1.0,
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            "terrain_names": ("pyramid_stairs",),
            "command_threshold": 0.3,
            "min_stride": 0.25,
            "target_stride": 0.35,
            "max_stride": 0.50,
            "min_height_change": 0.03,
            "same_step_penalty": 0.25,
        },
    )

    command_cfg = cfg.commands["base_velocity"]
    command_cfg.rel_standing_envs = 0.05
    command_cfg.random_velocity_terrain = ["perlin_rough_stand"]
    command_cfg.random_velocity_ranges = None
    command_cfg.turning_velocity_terrain = None
    command_cfg.turning_ang_vel_abs_range = (0.0, 0.0)
    command_cfg.standing_overrides_random_velocity = False
    command_cfg.random_ang_vel_deadband = 0.5
    command_cfg.random_lin_vel_deadband = 0.0
    return cfg


def instinct_g1_parkour_amp_no_shoe_ablate_cfg(
    *, play: bool = False, shoe: bool = False
) -> ManagerBasedRlEnvCfg:
    """Create the no-shoe command-distribution and push ablation task."""
    cfg = instinct_g1_parkour_amp_final_cfg(
        play=play,
        shoe=shoe,
        no_shoe_task_overrides=True,
    )
    terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    terrain_sub_terrains["perlin_rough"].wall_prob = [0.0, 0.0, 0.0, 0.0]
    terrain_sub_terrains["perlin_rough_stand"].wall_prob = [0.0, 0.0, 0.0, 0.0]
    command_cfg = cfg.commands["base_velocity"]
    command_cfg.rel_standing_envs = 0.10
    command_cfg.ranges.lin_vel_x = (-0.3, 1.2)
    command_cfg.ranges.lin_vel_y = (-0.25, 0.25)
    command_cfg.ranges.ang_vel_z = (-1.0, 1.0)
    command_cfg.random_velocity_terrain = ["perlin_rough"]
    command_cfg.turning_velocity_terrain = ["perlin_rough_stand"]
    command_cfg.turning_ang_vel_abs_range = (0.15, 0.8)
    command_cfg.standing_overrides_random_velocity = True
    command_cfg.random_ang_vel_deadband = 0.0

    if not play:
        cfg.events["push_robot"] = EventTermCfg(
            func=parkour_mdp.push_by_setting_velocity_without_stand,
            mode="interval",
            interval_range_s=(4.0, 8.0),
            params={
                "velocity_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.35, 0.35),
                    "yaw": (-0.3, 0.3),
                },
                "command_name": "base_velocity",
                "random_velocity_terrains_only": True,
                "additional_terrain_names": ("boxes", "hf_pyramid_slope_inv"),
            },
        )

    return cfg


def instinct_g1_parkour_amp_no_shoe_step_robust_cfg(
    *, play: bool = False, shoe: bool = False
) -> ManagerBasedRlEnvCfg:
    """Create the no-shoe stair-gait and omnidirectional robustness task."""
    cfg = instinct_g1_parkour_amp_no_shoe_ablate_cfg(play=play, shoe=shoe)
    command_cfg = cfg.commands["base_velocity"]
    command_cfg.random_velocity_terrain = ["perlin_rough", "perlin_rough_stand"]
    command_cfg.random_velocity_ranges = {
        "perlin_rough": {
            "lin_vel_x": (-0.3, 1.2),
            "lin_vel_y": (-0.25, 0.25),
            "ang_vel_z": (-1.0, 1.0),
        },
        "perlin_rough_stand": {
            "lin_vel_x": (0.0, 0.0),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (-1.0, 1.0),
        },
    }
    command_cfg.turning_velocity_terrain = None
    command_cfg.random_lin_vel_deadband = 0.15
    command_cfg.random_ang_vel_deadband = 0.5
    command_cfg.standing_overrides_random_velocity = True

    cfg.rewards["dont_wait"].weight = -0.5
    cfg.rewards["feet_flat_ori"].weight = -0.6
    cfg.rewards["feet_at_plane"].weight = -0.5
    return cfg


def instinct_g1_parkour_amp_no_shoe_stride_cfg(
    *, play: bool = False, shoe: bool = False
) -> ManagerBasedRlEnvCfg:
    """Add stair touchdown-stride shaping to the step-robust task."""
    cfg = instinct_g1_parkour_amp_no_shoe_step_robust_cfg(play=play, shoe=shoe)
    cfg.rewards["volume_points_penetration"].weight = -2.0
    cfg.rewards["feet_slide"].weight = -0.4
    cfg.rewards["foot_stumble"].weight = -0.5
    cfg.rewards["joint_deviation_hip"].weight = -0.25
    cfg.rewards["dof_acc_l2"].weight = -6.25e-8
    cfg.rewards["dof_vel_l2"].weight = -5.0e-5
    cfg.rewards["action_rate_l2"].weight = -0.0025
    cfg.rewards["feet_flat_ori"].weight = -0.3
    cfg.rewards["feet_at_plane"].weight = -0.25
    cfg.rewards["touchdown_stride_progress"] = RewardTermCfg(
        func=parkour_mdp.touchdown_stride_progress,
            weight=0.3,
        params={
            "sensor_name": "contact_forces",
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            "terrain_names": ("pyramid_stairs", "pyramid_stairs_inv"),
            "command_threshold": 0.3,
            "min_stride": 0.25,
            "target_stride": 0.35,
            "max_stride": 0.50,
            "min_height_change": 0.03,
            "same_step_penalty": 0.25,
        },
    )
    return cfg


def instinct_g1_parkour_hybrid_recovery_cfg(
    *, play: bool = False
) -> ManagerBasedRlEnvCfg:
    """Parkour observation contract with recovery resets on ordinary terrain."""
    cfg = instinct_g1_parkour_amp_no_shoe_stride_cfg(play=play)
    # Use the shoe depth task's quiet-standing costs without penalizing recovery.
    cfg.rewards["stand_still"].params.update(
        {
            "joint_velocity_scale": 2.0,
            "feet_airborne_scale": 2.0,
            "sensor_name": "contact_forces",
            "zero_command_threshold": 0.02,
            "upright_threshold": 0.9,
            "airborne_time_threshold": 0.08,
        }
    )
    # Match the depth teacher's tread-depth variation for ascending/descending stairs.
    terrain_sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    terrain_sub_terrains["pyramid_stairs"].step_width = (0.27, 0.33)
    terrain_sub_terrains["pyramid_stairs_inv"].step_width = (0.27, 0.33)
    from instinct_mj.tasks.locomotion.config.g1.blind_amp_rough_env_cfg import (
        blind_amp_observation_groups,
    )

    cfg.observations.update(blind_amp_observation_groups())
    command_cfg = cfg.commands["base_velocity"]
    command_cfg.route_state_enabled = True
    command_cfg.random_velocity_ranges = {
        "perlin_rough": {
            "lin_vel_x": (-0.3, 1.2),
            "lin_vel_y": (-0.25, 0.25),
            "ang_vel_z": (-1.0, 1.0),
        },
        "perlin_rough_stand": {
            "lin_vel_x": (0.0, 0.0),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (-1.0, 1.0),
        },
    }
    command_cfg.random_velocity_resampling_time_range = None
    command_cfg.random_velocity_rel_standing_envs = None
    command_cfg.random_lin_vel_deadband = 0.15
    command_cfg.random_ang_vel_deadband = 0.5
    cfg.events["setup_blind_amp_recovery"] = EventTermCfg(
        func=locomotion_mdp.setup_blind_amp_recovery,
        mode="startup",
        params={
            "recovery_buffer_name": "recovery",
            "recovery_env_ratio": 0.10,
            "max_delay_steps": 250,
            "command_name": "base_velocity",
            "terrain_names": ("perlin_rough", "perlin_rough_stand"),
            "immediate_termination_names": (),
        },
    )
    cfg.events["reset_from_recovery_motion"] = EventTermCfg(
        func=locomotion_mdp.reset_robot_from_motion_data,
        mode="reset",
        params={
            "motion_dir": os.path.join(_BLIND_AMP_MOTION_DIR, "WalkandRun"),
            "recovery_dir": os.path.join(_BLIND_AMP_MOTION_DIR, "Recovery"),
            "recovery_only": True,
        },
    )
    cfg.terminations["nan_detection"] = TerminationTermCfg(func=envs_mdp.nan_detection)
    cfg.terminations["gap_ankle_below_ground"] = TerminationTermCfg(
        func=parkour_mdp.gap_ankle_below_ground,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
        },
    )
    cfg.events["setup_blind_amp_recovery"].params["immediate_termination_names"] = (
        "nan_detection",
    )
    cfg.rewards["recovery_root_height"] = RewardTermCfg(
        func=locomotion_mdp.blind_amp_track_root_height,
        weight=1.0,
        params={
            "std": 0.3,
            "recovery_ratio": 3.5,
            "desired_height": 0.78,
            "only_recovery": True,
            "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
        },
    )
    cfg.metrics = {
        "recovery_env_fraction": MetricsTermCfg(func=locomotion_mdp.recovery_env_fraction),
        "recovery_upright_fraction": MetricsTermCfg(func=locomotion_mdp.recovery_upright_fraction),
        "recovery_mean_delay_steps": MetricsTermCfg(func=locomotion_mdp.recovery_mean_delay_steps),
    }
    cfg.monitors = {
        "parkour": MonitorTermCfg(
            func=parkour_mdp.ParkourRouteMonitorTerm,
            params={
                "command_name": "base_velocity",
                "fall_termination_names": (
                    "base_contact",
                    "bad_orientation",
                    "root_height",
                    "gap_ankle_below_ground",
                ),
                "illegal_contact_termination_names": ("base_contact",),
                "exclude_recovery": True,
            },
        )
    }
    return cfg
