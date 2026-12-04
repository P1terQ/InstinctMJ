"""Register Instinct Mj parkour G1 tasks."""

# Copyright (c) 2022-2025, The Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
from functools import partial

from instinct_mj.tasks.registry import register_instinct_task

from .agents.instinct_rl_amp_cfg import G1ParkourPPORunnerCfg
from .agents.instinct_rl_belief_cfg import G1DepthBeliefRunnerCfg
from .agents.instinct_rl_terrain_scan_cfg import G1TerrainScanRunnerCfg
from .agents.instinct_rl_hybrid_cfg import (
    g1_parkour_aligned_blind_teacher_instinct_rl_cfg,
    g1_parkour_aligned_blind_teacher_shoe_instinct_rl_cfg,
    g1_parkour_aligned_blind_teacher_shoe_omni_instinct_rl_cfg,
    g1_parkour_aligned_blind_teacher_shoe_stand_turn_instinct_rl_cfg,
    g1_parkour_hybrid_student_instinct_rl_cfg,
    g1_parkour_hybrid_student_recurrent_instinct_rl_cfg,
    g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg,
    g1_parkour_hybrid_student_blind_scale_instinct_rl_cfg,
    g1_parkour_hybrid_student_no_shoe_instinct_rl_cfg,
    g1_parkour_hybrid_student_native_amp_instinct_rl_cfg,
)
from .agents.instinct_rl_hybrid_ablation_cfg import (
    HYBRID_ABLATION_TASKS,
    g1_parkour_hybrid_ablation_instinct_rl_cfg,
)
from instinct_mj.rl.hybrid_student import HybridTeacherStudentRunner
from instinct_mj.rl.amp_runner import ContractAlignedAmpOnPolicyRunner


def _parkour_amp_env_cfg(play: bool, shoe: bool = True):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_final_cfg

    return instinct_g1_parkour_amp_final_cfg(play=play, shoe=shoe)


def _parkour_amp_no_shoe_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_cfg

    return instinct_g1_parkour_amp_no_shoe_cfg(play=play)


def _parkour_amp_no_shoe_edge_curriculum_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg

    cfg = instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg(play=play)
    foot_volume = next(sensor for sensor in cfg.scene.sensors if sensor.name == "leg_volume_points")
    foot_volume.points_generator.x_min = -0.06
    foot_volume.points_generator.x_max = 0.14
    return cfg


def _parkour_amp_no_shoe_ablate_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_ablate_cfg

    return instinct_g1_parkour_amp_no_shoe_ablate_cfg(play=play)


def _parkour_amp_no_shoe_step_robust_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_step_robust_cfg

    return instinct_g1_parkour_amp_no_shoe_step_robust_cfg(play=play)


def _parkour_amp_no_shoe_stride_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_stride_cfg

    return instinct_g1_parkour_amp_no_shoe_stride_cfg(play=play)


def _parkour_amp_shoe_stride_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_stride_cfg

    return instinct_g1_parkour_amp_no_shoe_stride_cfg(play=play, shoe=True)


def _parkour_amp_shoe_original_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_shoe_original_cfg

    return instinct_g1_parkour_amp_shoe_original_cfg(play=play)


def _parkour_amp_shoe_edge_curriculum_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_shoe_edge_curriculum_cfg

    return instinct_g1_parkour_amp_shoe_edge_curriculum_cfg(play=play)


def _parkour_amp_hybrid_student_env_cfg(play: bool):
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_hybrid_recovery_cfg

    return instinct_g1_parkour_hybrid_recovery_cfg(play=play)


def _parkour_amp_hybrid_student_blind_scale_env_cfg(play: bool):
    from instinct_mj.tasks.locomotion.config.g1.blind_amp_rough_env_cfg import AMP_G1_ACTION_SCALE

    cfg = _parkour_amp_hybrid_student_env_cfg(play=play)
    cfg.actions["joint_pos"].scale = copy.deepcopy(AMP_G1_ACTION_SCALE)
    return cfg


def _parkour_amp_hybrid_student_no_shoe_native_env_cfg(play: bool):
    from mjlab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg
    from mjlab.envs.mdp import dr
    from mjlab.utils.noise import UniformNoiseCfg
    from instinct_mj.tasks.locomotion.mdp import native_amp_proprio
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg

    cfg = _parkour_amp_hybrid_student_blind_scale_env_cfg(play=play)
    depth_cfg = instinct_g1_parkour_amp_no_shoe_edge_curriculum_cfg(play=False)
    foot_volume = next(sensor for sensor in cfg.scene.sensors if sensor.name == "leg_volume_points")
    foot_volume.points_generator.x_min = -0.06
    foot_volume.points_generator.x_max = 0.14
    terrain = cfg.scene.terrain.terrain_generator
    depth_terrain = depth_cfg.scene.terrain.terrain_generator
    rough_names = ("perlin_rough", "perlin_rough_stand")
    terrain.sub_terrains = {
        name: terrain.sub_terrains[name] for name in rough_names
    }
    terrain.sub_terrains["perlin_rough"].proportion = 0.20
    terrain.sub_terrains["perlin_rough_stand"].proportion = 0.10
    parkour_proportion = sum(
        term.proportion
        for name, term in depth_terrain.sub_terrains.items()
        if name not in rough_names
    )
    for name, term in depth_terrain.sub_terrains.items():
        if name in rough_names:
            continue
        terrain.sub_terrains[name] = copy.deepcopy(term)
        terrain.sub_terrains[name].proportion *= 0.70 / parkour_proportion
        cfg.commands["base_velocity"].velocity_ranges[name] = copy.deepcopy(
            depth_cfg.commands["base_velocity"].velocity_ranges[name]
        )
    terrain.sub_terrain_horizontal_scales = copy.deepcopy(
        depth_terrain.sub_terrain_horizontal_scales
    )
    terrain.num_cols = max(terrain.num_cols, 20)

    stair_sensor = next(
        sensor for sensor in depth_cfg.scene.sensors if sensor.name == "stair_foot_contacts"
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (copy.deepcopy(stair_sensor),)
    for reward_name in (
        "foot_stumble",
        "feet_near_edge",
        "volume_points_penetration",
        "swing_min_clearance",
    ):
        cfg.rewards[reward_name] = copy.deepcopy(depth_cfg.rewards[reward_name])
    stair_terrain_names = (
        "pyramid_stairs",
        "pyramid_stairs_inv",
        "pyramid_stairs_high",
        "pyramid_stairs_inv_high",
        "step",
    )
    cfg.rewards["foot_stumble"].params["stair_terrain_names"] = stair_terrain_names
    cfg.rewards["feet_near_edge"].params["stair_terrain_names"] = stair_terrain_names
    cfg.rewards["swing_min_clearance"].weight = -0.2
    cfg.rewards["swing_min_clearance"].params["terrain_names"] = stair_terrain_names
    cfg.rewards.pop("touchdown_stride_progress", None)

    noise = (0.2,) * 3 + (0.05,) * 3 + (0.0,) * 3 + (0.01,) * 29 + (0.5,) * 29 + (0.0,) * 29
    cfg.observations["policy"].terms["amp_proprio"] = ObservationTermCfg(
        func=native_amp_proprio,
        params={
            "command_name": "base_velocity",
            "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
        },
        noise=UniformNoiseCfg(n_min=tuple(-x for x in noise), n_max=noise),
        history_length=4,
        flatten_history_dim=True,
    )
    teacher_policy = copy.deepcopy(cfg.observations["policy"])
    for term in teacher_policy.terms.values():
        term.noise = None
    teacher_policy.enable_corruption = False
    cfg.observations["teacher_policy"] = teacher_policy
    cfg.events["encoder_bias"] = EventTermCfg(
        func=dr.encoder_bias,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "bias_range": (-0.015, 0.015),
        },
    )
    cfg.events["base_com"] = EventTermCfg(
        func=dr.body_com_offset,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
            "operation": "add",
            "ranges": {
                0: (-0.025, 0.025),
                1: (-0.025, 0.025),
                2: (-0.03, 0.03),
            },
        },
    )
    if play:
        cfg.observations["policy"].enable_corruption = False
    return cfg


def _parkour_amp_hybrid_student_native_amp_shoe_env_cfg(play: bool):
    from mjlab.managers import ObservationTermCfg, SceneEntityCfg
    from mjlab.utils.noise import UniformNoiseCfg
    from instinct_mj.tasks.locomotion.mdp import native_amp_proprio
    from .g1_parkour_target_amp_cfg import (
        _parkour_g1_with_shoe_spec,
        instinct_g1_parkour_amp_shoe_edge_curriculum_cfg,
    )

    cfg = _parkour_amp_hybrid_student_blind_scale_env_cfg(play=play)
    # Keep the hybrid rough commands/recovery, and reuse the depth teacher's
    # parkour geometry and target sampling with its mixture scaled to 70%.
    depth_cfg = instinct_g1_parkour_amp_shoe_edge_curriculum_cfg(play=False)
    terrain = cfg.scene.terrain.terrain_generator
    depth_terrain = depth_cfg.scene.terrain.terrain_generator
    rough_names = ("perlin_rough", "perlin_rough_stand")
    terrain.sub_terrains = {
        name: terrain.sub_terrains[name] for name in rough_names
    }
    terrain.sub_terrains["perlin_rough"].proportion = 0.20
    terrain.sub_terrains["perlin_rough_stand"].proportion = 0.10
    parkour_proportion = sum(
        term.proportion for name, term in depth_terrain.sub_terrains.items()
        if name not in rough_names
    )
    for name, term in depth_terrain.sub_terrains.items():
        if name in rough_names:
            continue
        terrain.sub_terrains[name] = copy.deepcopy(term)
        terrain.sub_terrains[name].proportion *= 0.70 / parkour_proportion
        cfg.commands["base_velocity"].velocity_ranges[name] = copy.deepcopy(
            depth_cfg.commands["base_velocity"].velocity_ranges[name]
        )
    terrain.sub_terrain_horizontal_scales = copy.deepcopy(
        depth_terrain.sub_terrain_horizontal_scales
    )
    # At least 20 columns are needed to represent every terrain in this mixture.
    terrain.num_cols = max(terrain.num_cols, 20)
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.spec_fn = _parkour_g1_with_shoe_spec
    robot_cfg.collisions = tuple()
    noise = (0.2,) * 3 + (0.05,) * 3 + (0.0,) * 3 + (0.01,) * 29 + (0.5,) * 29 + (0.0,) * 29
    cfg.observations["policy"].terms["amp_proprio"] = ObservationTermCfg(
        func=native_amp_proprio,
        params={
            "command_name": "base_velocity",
            "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
        },
        noise=UniformNoiseCfg(n_min=tuple(-x for x in noise), n_max=noise),
        history_length=4,
        flatten_history_dim=True,
    )
    return cfg


def _parkour_amp_aligned_blind_teacher_env_cfg(play: bool):
    from instinct_mj.tasks.locomotion.config.g1.blind_amp_rough_env_cfg import (
        instinct_g1_blind_amp_rough_no_shoe_env_cfg,
    )
    from .g1_parkour_target_amp_cfg import instinct_g1_parkour_amp_no_shoe_stride_cfg

    cfg = instinct_g1_blind_amp_rough_no_shoe_env_cfg(play=play)
    observation_contract = instinct_g1_parkour_amp_no_shoe_stride_cfg(play=play)
    # Raw actions and previous-action observations must have the same units
    # when transferring the blind policy to the hybrid student.
    cfg.actions["joint_pos"].scale = copy.deepcopy(
        observation_contract.actions["joint_pos"].scale
    )
    camera_cfg = next(
        sensor_cfg
        for sensor_cfg in observation_contract.scene.sensors
        if sensor_cfg.name == "camera"
    )
    cfg.scene.sensors = cfg.scene.sensors + (copy.deepcopy(camera_cfg),)
    cfg.observations["policy"] = copy.deepcopy(observation_contract.observations["policy"])
    cfg.observations["critic"] = copy.deepcopy(observation_contract.observations["critic"])
    return cfg


def _parkour_amp_aligned_blind_teacher_shoe_env_cfg(play: bool):
    from mjlab.managers import RewardTermCfg
    import instinct_mj.tasks.locomotion.mdp as locomotion_mdp
    from instinct_mj.tasks.locomotion.config.g1.blind_amp_rough_env_cfg import AMP_G1_ACTION_SCALE
    from .g1_parkour_target_amp_cfg import _parkour_g1_with_shoe_spec

    cfg = _parkour_amp_aligned_blind_teacher_env_cfg(play=play)
    # Keep the blind AMP teacher in its native action units.  The aligned
    # observation contract is still used, but changing the action scale here
    # changes the physical gait and can degrade the teacher itself.
    cfg.actions["joint_pos"].scale = copy.deepcopy(AMP_G1_ACTION_SCALE)
    robot_cfg_with_shoe = copy.deepcopy(cfg.scene.entities["robot"])
    robot_cfg_with_shoe.spec_fn = _parkour_g1_with_shoe_spec
    robot_cfg_with_shoe.collisions = tuple()
    cfg.scene.entities["robot"] = robot_cfg_with_shoe
    cfg.rewards["stand_still"] = RewardTermCfg(
        func=locomotion_mdp.stand_still,
        weight=-0.2,
        params={
            "command_name": "base_velocity",
            "mask_recovery": True,
            "joint_vel_scale": 0.01,
        },
    )
    cfg.rewards["stand_still_foot_slip"] = copy.deepcopy(cfg.rewards["foot_slip"])
    cfg.rewards["stand_still_foot_slip"].weight = -0.125
    cfg.rewards["stand_still_foot_slip"].params.update(
        {"standing_only": True, "mask_recovery": True}
    )
    return cfg


def _parkour_amp_aligned_blind_teacher_shoe_omni_env_cfg(play: bool):
    cfg = _parkour_amp_aligned_blind_teacher_shoe_env_cfg(play=play)
    command = cfg.commands["base_velocity"]
    command.rel_standing_envs = 0.10
    command.rel_heading_envs = 0.20
    command.low_speed_env_ratio = 0.25
    command.low_speed_ranges = {
        "lin_vel_x": (-0.6, 0.6),
        "lin_vel_y": (-0.5, 0.5),
        "ang_vel_z": (-0.5, 0.5),
    }
    cfg.rewards["track_anchor_linear_velocity"].weight = 1.5
    cfg.rewards["track_anchor_linear_velocity"].params["std"] = 0.8
    cfg.rewards["track_anchor_angular_velocity"].weight = 1.5
    cfg.rewards["track_anchor_angular_velocity"].params["std"] = 0.8
    return cfg


def _parkour_amp_aligned_blind_teacher_shoe_stand_turn_env_cfg(play: bool):
    cfg = _parkour_amp_aligned_blind_teacher_shoe_env_cfg(play=play)
    command = cfg.commands["base_velocity"]
    command.rel_standing_envs = 0.08
    command.in_place_turn_env_ratio = 0.05
    command.in_place_turn_yaw_range = (0.3, 0.8)
    return cfg


def _depth_belief_env_cfg(play: bool, shoe: bool = True):
    from .g1_depth_belief_cfg import g1_depth_belief_env_cfg

    return g1_depth_belief_env_cfg(play=play, shoe=shoe)


def _terrain_scan_env_cfg(play: bool, shoe: bool = True):
    from .g1_terrain_scan_parkour_cfg import g1_terrain_scan_parkour_env_cfg

    return g1_terrain_scan_parkour_env_cfg(play=play, shoe=shoe)


def _parkour_amp_no_shoe_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_no_shoe"
    return cfg


def _parkour_amp_no_shoe_edge_curriculum_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_no_shoe_edge_curriculum"
    cfg.max_iterations = 28_000
    return cfg


def _parkour_amp_no_shoe_ablate_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_noshoe_ablate"
    return cfg


def _parkour_amp_no_shoe_step_robust_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_noshoe_step_robust"
    return cfg


def _parkour_amp_no_shoe_stride_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_noshoe_stride"
    return cfg


def _parkour_amp_shoe_stride_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_shoe_stride"
    return cfg


def _parkour_amp_shoe_original_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_shoe_original"
    return cfg


def _parkour_amp_shoe_edge_curriculum_rl_cfg():
    cfg = G1ParkourPPORunnerCfg()
    cfg.experiment_name = "g1_parkour_shoe_edge_curriculum"
    cfg.max_iterations = 28_000
    return cfg


def _terrain_scan_no_shoe_rl_cfg():
    cfg = G1TerrainScanRunnerCfg()
    cfg.experiment_name = "g1_terrain_scan_parkour_no_shoe"
    return cfg


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-v0",
    env_cfg_factory=lambda: _parkour_amp_env_cfg(play=False, shoe=True),
    play_env_cfg_factory=lambda: _parkour_amp_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1ParkourPPORunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Depth-Belief-G1-v0",
    env_cfg_factory=lambda: _depth_belief_env_cfg(play=False, shoe=True),
    play_env_cfg_factory=lambda: _depth_belief_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1DepthBeliefRunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Depth-Belief-G1-Play-v0",
    env_cfg_factory=lambda: _depth_belief_env_cfg(play=True, shoe=True),
    play_env_cfg_factory=lambda: _depth_belief_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1DepthBeliefRunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Terrain-Scan-G1-v0",
    env_cfg_factory=lambda: _terrain_scan_env_cfg(play=False, shoe=True),
    play_env_cfg_factory=lambda: _terrain_scan_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1TerrainScanRunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-NoShoe-v0",
    env_cfg_factory=lambda: _parkour_amp_no_shoe_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_no_shoe_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_no_shoe_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0",
    env_cfg_factory=lambda: _parkour_amp_no_shoe_edge_curriculum_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_no_shoe_edge_curriculum_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_no_shoe_edge_curriculum_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0",
    env_cfg_factory=lambda: _parkour_amp_no_shoe_ablate_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_no_shoe_ablate_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_no_shoe_ablate_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0",
    env_cfg_factory=lambda: _parkour_amp_no_shoe_step_robust_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_no_shoe_step_robust_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_no_shoe_step_robust_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-NoShoe-Stride-v0",
    env_cfg_factory=lambda: _parkour_amp_no_shoe_stride_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_no_shoe_stride_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_no_shoe_stride_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Shoe-Stride-v0",
    env_cfg_factory=lambda: _parkour_amp_shoe_stride_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_shoe_stride_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_shoe_stride_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Shoe-Original-v0",
    env_cfg_factory=lambda: _parkour_amp_shoe_original_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_shoe_original_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_shoe_original_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0",
    env_cfg_factory=lambda: _parkour_amp_shoe_edge_curriculum_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_shoe_edge_curriculum_env_cfg(play=True),
    instinct_rl_cfg_factory=_parkour_amp_shoe_edge_curriculum_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-Recurrent-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_recurrent_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_teacher_encoder_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-BlindScale-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_blind_scale_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_blind_scale_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_blind_scale_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NoShoe-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_no_shoe_native_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_no_shoe_native_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_no_shoe_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0",
    env_cfg_factory=lambda: _parkour_amp_hybrid_student_native_amp_shoe_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_native_amp_shoe_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_hybrid_student_native_amp_instinct_rl_cfg,
    runner_cls=HybridTeacherStudentRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-v0",
    env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_aligned_blind_teacher_instinct_rl_cfg,
    runner_cls=ContractAlignedAmpOnPolicyRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-Shoe-v0",
    env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_aligned_blind_teacher_shoe_instinct_rl_cfg,
    runner_cls=ContractAlignedAmpOnPolicyRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-Shoe-Omni-v0",
    env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_omni_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_omni_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_aligned_blind_teacher_shoe_omni_instinct_rl_cfg,
    runner_cls=ContractAlignedAmpOnPolicyRunner,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-Shoe-StandTurn-v0",
    env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_stand_turn_env_cfg(play=False),
    play_env_cfg_factory=lambda: _parkour_amp_aligned_blind_teacher_shoe_stand_turn_env_cfg(play=True),
    instinct_rl_cfg_factory=g1_parkour_aligned_blind_teacher_shoe_stand_turn_instinct_rl_cfg,
    runner_cls=ContractAlignedAmpOnPolicyRunner,
)


for _variant, _task_id in HYBRID_ABLATION_TASKS.items():
    register_instinct_task(
        task_id=_task_id,
        env_cfg_factory=lambda: _parkour_amp_hybrid_student_blind_scale_env_cfg(play=False),
        play_env_cfg_factory=lambda: _parkour_amp_hybrid_student_blind_scale_env_cfg(play=True),
        instinct_rl_cfg_factory=partial(g1_parkour_hybrid_ablation_instinct_rl_cfg, _variant),
        runner_cls=HybridTeacherStudentRunner,
    )


register_instinct_task(
    task_id="Instinct-Parkour-Terrain-Scan-G1-NoShoe-v0",
    env_cfg_factory=lambda: _terrain_scan_env_cfg(play=False, shoe=False),
    play_env_cfg_factory=lambda: _terrain_scan_env_cfg(play=True, shoe=False),
    instinct_rl_cfg_factory=_terrain_scan_no_shoe_rl_cfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Terrain-Scan-G1-Play-v0",
    env_cfg_factory=lambda: _terrain_scan_env_cfg(play=True, shoe=True),
    play_env_cfg_factory=lambda: _terrain_scan_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1TerrainScanRunnerCfg,
)


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-G1-Play-v0",
    env_cfg_factory=lambda: _parkour_amp_env_cfg(play=True, shoe=True),
    play_env_cfg_factory=lambda: _parkour_amp_env_cfg(play=True, shoe=True),
    instinct_rl_cfg_factory=G1ParkourPPORunnerCfg,
)
