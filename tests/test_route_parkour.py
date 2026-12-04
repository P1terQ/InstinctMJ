from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import math
import torch
from mjlab.viewer import ViewerConfig

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import PrivilegedTeacherStudentRunner
from instinct_mj.rl.hybrid_student import HybridDepthStudent, HybridTeacherPPO
from instinct_mj.scripts.instinct_rl.play import (
  _camera_image_shape,
  _enable_camera_debug_visualization,
  _enable_foot_scan_debug_visualization,
  _enable_native_show_all_envs_for_terrain_scan,
  _enable_terrain_scan_debug_visualization,
  _enable_virtual_edge_debug_visualization,
  _resolve_observation_component_slice,
  _wrap_policy_with_depth_debug,
  _ViewerEnvAdapter,
)
from instinct_mj.scripts.instinct_rl.train import TrainConfig, _apply_clean_terrain_scan_ablation
from instinct_mj.tasks.parkour import mdp as parkour_mdp
from instinct_mj.tasks.parkour.config.g1.g1_terrain_scan_parkour_cfg import set_g1_terrain_scan_clean_scan
from instinct_mj.tasks.parkour.mdp.commands import PoseVelocityCommand
from instinct_mj.tasks.registry import (
  load_env_cfg,
  load_instinct_rl_cfg,
  load_runner_cls,
)
from instinct_mj.utils.noise import DepthOodNoiseCfg, DepthSkyArtifactNoiseCfg, DepthSteroNoiseCfg


class RouteParkourCfgTest(unittest.TestCase):
  def test_slope_foot_orientation_tracks_surface_without_relaxing_stairs(self) -> None:
    angle = math.radians(20.0)
    quat = torch.tensor([math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0])
    robot = SimpleNamespace(data=SimpleNamespace(
      body_link_quat_w=quat.repeat(4, 2, 1),
      gravity_vec_w=torch.tensor([[0.0, 0.0, -1.0]]).repeat(4, 1),
    ))
    normal = torch.tensor([math.sin(angle), 0.0, math.cos(angle)])
    normals = normal.repeat(4, 2, 1)
    normals[3] = torch.nan
    scanner = SimpleNamespace(data=SimpleNamespace(
      distances=torch.tensor([[1.0, 1.0]] * 3 + [[-1.0, -1.0]]), normals_w=normals,
    ))
    scene = {'robot': robot, 'left': scanner, 'right': scanner,
             'contact': SimpleNamespace(data=SimpleNamespace(force_history=torch.ones(4, 2, 1, 3)))}
    command = SimpleNamespace(terrain_name_indices={'slope': torch.tensor([True, True, False, True])})
    env = SimpleNamespace(scene=scene, device='cpu', command_manager=SimpleNamespace(get_term=lambda _: command))
    params = dict(sensor_name='contact', asset_cfg=SimpleNamespace(name='robot', body_ids=slice(None)))
    old_cost = parkour_mdp.feet_orientation_contact(env, **params)
    torch.testing.assert_close(old_cost, torch.full((4,), 2 * math.sin(angle)))
    new_cost = parkour_mdp.feet_orientation_contact(
      env, **params, surface_normal_terrain_names=('slope',), height_sensor_names=('left', 'right'),
    )
    torch.testing.assert_close(new_cost, torch.tensor([0.0, 0.0, 2 * math.sin(angle), 0.0]), atol=1e-6, rtol=1e-6)
    # A horizontal foot on a slope must still be penalized.
    robot.data.body_link_quat_w[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    cost = parkour_mdp.feet_orientation_contact(
      env, **params, surface_normal_terrain_names=('slope',), height_sensor_names=('left', 'right'),
    )
    torch.testing.assert_close(cost[:3], torch.tensor([2 * math.sin(angle), 2 * math.sin(angle), 0.0]))

  def test_stand_still_motion_cost_only_applies_to_upright_zero_command_outside_recovery(self) -> None:
    commands = torch.zeros(8, 3)
    commands[3, 0] = 0.2
    commands[4, 2] = 0.2
    gravity = torch.tensor([[0.0, 0.0, -1.0]]).repeat(8, 1)
    gravity[5, 2] = -0.5
    velocities = torch.ones(8, 29)
    velocities[0] = 0.0
    velocities[7] = 0.0
    air_time = torch.full((8, 2), 0.2)
    air_time[0] = 0.0
    air_time[1, 1] = 0.0
    air_time[7] = 0.04
    robot = SimpleNamespace(data=SimpleNamespace(
      joint_pos=torch.zeros(8, 29), default_joint_pos=torch.zeros(8, 29),
      joint_vel=velocities, projected_gravity_b=gravity,
    ))
    env = SimpleNamespace(
      scene={"robot": robot, "contact_forces": SimpleNamespace(data=SimpleNamespace(current_air_time=air_time))},
      command_manager=SimpleNamespace(get_command=lambda name: commands),
      termination_manager=SimpleNamespace(_recovery_env_mask=torch.tensor([False] * 6 + [True, False])),
    )
    params = dict(command_name="base_velocity", offset=0.0, joint_velocity_scale=2.0, feet_airborne_scale=2.0)
    costs = parkour_mdp.stand_still(env, **params)
    torch.testing.assert_close(costs, torch.tensor([0.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Non-recovery tasks have no recovery mask; zero-command motion must still be penalized.
    env.termination_manager = SimpleNamespace()
    self.assertEqual(parkour_mdp.stand_still(env, **params)[6].item(), 6.0)
    # Existing callers retain the original pose cost and constant offset.
    torch.testing.assert_close(
      parkour_mdp.stand_still(env, command_name="base_velocity", offset=4.0),
      torch.tensor([-4.0, -4.0, -4.0, 0.0, 0.0, -4.0, -4.0, -4.0]),
    )

  def test_step_terrain_randomizes_length_and_contributes_box_edges(self) -> None:
    import mujoco
    import numpy as np

    from instinct_mj.terrains.primitive import BoxPlatformStepTerrainCfg
    from instinct_mj.terrains.terrain_importer import TerrainImporter

    lengths = []
    start_offsets = []
    for seed in range(8):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      terrain_cfg = BoxPlatformStepTerrainCfg(
        proportion=1.0,
        size=(8.0, 8.0),
        step_height_range=(0.05, 0.45),
        platform_length_range=(0.4, 0.8),
        platform_start_offset_range=(0.5, 1.2),
        surface_pitch_range=(0.0, 0.0),
        ground_pitch_range=(0.0, 0.0),
        border_width=1.0,
      )
      output = terrain_cfg.function(0.5, spec, np.random.default_rng(seed))
      platform = output.geometries[1].geom
      lengths.append(float(2.0 * platform.size[0]))
      start_offsets.append(float(platform.pos[0] - platform.size[0] - 0.5 * terrain_cfg.size[0]))

    self.assertGreaterEqual(min(lengths), 0.4)
    self.assertLessEqual(max(lengths), 0.8)
    self.assertGreater(max(lengths) - min(lengths), 0.2)
    self.assertGreaterEqual(min(start_offsets), 0.5)
    self.assertLessEqual(max(start_offsets), 1.2)
    self.assertGreater(max(start_offsets) - min(start_offsets), 0.3)

    importer = TerrainImporter.__new__(TerrainImporter)
    importer._spec = spec
    edge_segments = importer._collect_terrain_box_top_edge_segments()
    front_x = float(platform.pos[0] - platform.size[0])
    back_x = float(platform.pos[0] + platform.size[0])
    edge_x = edge_segments[:, [0, 3]]
    self.assertTrue(np.any(np.all(np.isclose(edge_x, front_x), axis=1)))
    self.assertTrue(np.any(np.all(np.isclose(edge_x, back_x), axis=1)))

  def test_hybrid_student_null_token_attention(self) -> None:
    obs_format = {
      "policy": {
        "base_ang_vel": (24,),
        "projected_gravity": (24,),
        "velocity_commands": (24,),
        "joint_pos": (232,),
        "joint_vel": (232,),
        "actions": (232,),
        "depth_image": (8, 18, 32),
      },
      "critic": {
        "base_lin_vel": (24,),
        "base_ang_vel": (24,),
        "projected_gravity": (24,),
        "velocity_commands": (24,),
        "joint_pos": (232,),
        "joint_vel": (232,),
        "actions": (232,),
        "depth_image": (8, 18, 32),
      },
    }
    student = HybridDepthStudent(obs_format, num_actions=29, depth_latent_size=16)
    observations = torch.randn(3, sum(math.prod(shape) for shape in obs_format["policy"].values()))
    critic_observations = torch.randn(3, sum(math.prod(shape) for shape in obs_format["critic"].values()))

    actions = student.act_inference(observations)
    self.assertEqual(actions.shape, (3, 29))
    self.assertEqual(student.last_attention.shape, (3, 1 + 9 * 16))
    torch.testing.assert_close(student.last_attention.sum(dim=-1), torch.ones(3))
    torch.testing.assert_close(student.last_visual_mass, 1.0 - student.last_attention[:, :1])
    self.assertEqual(student.evaluate(critic_observations).shape, (3, 1))

    blind_student = HybridDepthStudent(obs_format, num_actions=29, depth_latent_size=16, blind_mode=True)
    blind_student.act_inference(observations)
    torch.testing.assert_close(blind_student.last_attention[:, 0], torch.ones(3))
    torch.testing.assert_close(blind_student.last_attention[:, 1:], torch.zeros(3, 9 * 16))
    torch.testing.assert_close(blind_student.last_visual_mass, torch.zeros(3, 1))

  def test_recurrent_depth_student_starts_blind_and_learns_from_ordered_frames(self) -> None:
    obs_format = {
      "policy": {"base_ang_vel": (3,), "depth_image": (8, 18, 32)},
      "critic": {"base_ang_vel": (3,), "depth_image": (8, 18, 32)},
    }
    student = HybridDepthStudent(obs_format, num_actions=2, depth_latent_size=8, recurrent_depth=True)
    blind = HybridDepthStudent(obs_format, num_actions=2, depth_latent_size=8, blind_mode=True)
    compatible = {
      name: value for name, value in blind.state_dict().items()
      if name in student.state_dict() and student.state_dict()[name].shape == value.shape
    }
    student.load_state_dict(compatible, strict=False)
    observations = torch.randn(2, 3 + 8 * 18 * 32)
    torch.testing.assert_close(student.act_inference(observations), blind.act_inference(observations))
    self.assertIsNone(student.last_attention)
    self.assertIsNone(student.last_visual_mass)
    self.assertEqual(student.evaluate(observations).shape, (2, 1))

    student.act_inference(observations).square().mean().backward()
    self.assertGreater(student.depth_encoder.frame_projection.weight.grad.abs().sum().item(), 0.0)
    with torch.no_grad():
      student.depth_encoder.frame_projection.weight.normal_(std=0.01)
    depth_a = torch.zeros(2, 8, 18, 32)
    depth_a[:, 0, :4, :4] = 1.0
    depth_b = depth_a.flip(1)
    features_a = student.depth_encoder(depth_a)
    features_b = student.depth_encoder(depth_b)
    self.assertGreater((features_a - features_b).abs().max().item(), 0.0)

  def test_recurrent_hybrid_task_keeps_legacy_student_config(self) -> None:
    legacy = load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0")
    recurrent = load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Hybrid-Student-Recurrent-v0")
    self.assertFalse(legacy.policy.recurrent_depth)
    self.assertTrue(recurrent.policy.recurrent_depth)
    self.assertNotEqual(legacy.experiment_name, recurrent.experiment_name)
    self.assertEqual(legacy.algorithm.blind_teacher_checkpoint, recurrent.algorithm.blind_teacher_checkpoint)
    self.assertEqual(legacy.algorithm.depth_teacher_checkpoint, recurrent.algorithm.depth_teacher_checkpoint)

  def test_hybrid_adaptive_supervision_uses_lower_body_teacher_disagreement(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.disagreement_action_dim = 15
    algorithm.disagreement_start_ratio = 1.0
    algorithm.disagreement_full_ratio = 2.0
    algorithm.disagreement_ema_decay = 0.99
    algorithm.critical_importance_max = 4.0
    algorithm.terrain_balanced_distillation = True

    blind_action = torch.zeros(4, 29)
    depth_action = torch.zeros(4, 29)
    depth_action[0, 15:] = 10.0
    depth_action[1, :15] = 0.25
    depth_action[2, :15] = 1.0
    depth_action[3, :15] = 0.5
    disagreement = algorithm._teacher_disagreement(blind_action, depth_action)
    torch.testing.assert_close(disagreement[0], torch.zeros(1))
    torch.testing.assert_close(disagreement[1:, 0], torch.tensor([0.25, 1.0, 0.5]))

    route = torch.ones(4, 1)
    terrain_group = torch.tensor([[1], [1], [1], [2]])
    criticality, importance = algorithm._adaptive_supervision(disagreement, route, terrain_group)
    self.assertEqual(float(criticality[0]), 0.0)
    self.assertGreater(float(importance[2]), float(importance[1]))
    self.assertGreaterEqual(float(importance.min()), 1.0)
    self.assertLessEqual(float(importance.max()), 4.0)

  def test_hybrid_adaptive_supervision_uses_terrain_ema_baseline(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.disagreement_start_ratio = 1.0
    algorithm.disagreement_full_ratio = 2.0
    algorithm.disagreement_ema_decay = 0.5
    algorithm.critical_importance_max = 4.0
    algorithm.terrain_balanced_distillation = True

    route = torch.ones(3, 1)
    terrain_group = torch.ones(3, 1, dtype=torch.long)
    algorithm._adaptive_supervision(
      torch.tensor([[1.0], [1.0], [1.0]]), route, terrain_group, update_ema=True
    )
    criticality, importance = algorithm._adaptive_supervision(
      torch.tensor([[1.0], [1.0], [3.0]]), route, terrain_group, update_ema=False
    )

    self.assertEqual(float(algorithm._disagreement_ema[1]), 1.0)
    torch.testing.assert_close(criticality[:, 0], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(importance[:, 0], torch.tensor([1.0, 1.0, 4.0]))

  def test_hybrid_distillation_schedule_does_not_scale_attention(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.blind_distillation_coef = 0.25
    algorithm.depth_distillation_coef = 1.0
    algorithm.blind_distillation_final_coef = 0.10
    algorithm.depth_distillation_final_coef = 0.25
    algorithm.distillation_decay_start_iteration = 10_000
    algorithm.distillation_decay_end_iteration = 15_000
    algorithm.attention_off_coef = 0.05
    algorithm.attention_on_coef = 1.0

    algorithm.current_learning_iteration = 10_000
    self.assertEqual(algorithm._distillation_coefs(), (0.25, 1.0))
    algorithm.current_learning_iteration = 12_500
    blind_coef, depth_coef = algorithm._distillation_coefs()
    self.assertAlmostEqual(blind_coef, 0.175)
    self.assertAlmostEqual(depth_coef, 0.625)
    algorithm.current_learning_iteration = 15_000
    self.assertEqual(algorithm._distillation_coefs(), (0.10, 0.25))
    self.assertEqual(algorithm.attention_off_coef, 0.05)
    self.assertEqual(algorithm.attention_on_coef, 1.0)

  def test_hybrid_depth_loss_balances_terrain_groups(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.terrain_balanced_distillation = True
    values = torch.tensor([[1.0], [1.0], [9.0]])
    importance = torch.ones_like(values)
    route = torch.ones_like(values)
    terrain_group = torch.tensor([[1], [1], [2]])

    balanced = algorithm._terrain_balanced_mean(values, importance, route, terrain_group)

    torch.testing.assert_close(balanced, torch.tensor(5.0))

  def test_g1_terrain_scan_task_replaces_depth_with_noisy_scan(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Terrain-Scan-G1-v0")
    sensor_names = tuple(sensor.name for sensor in cfg.scene.sensors)

    self.assertIn("terrain_scan", sensor_names)
    self.assertNotIn("camera", sensor_names)
    terrain_scan = next(sensor for sensor in cfg.scene.sensors if sensor.name == "terrain_scan")
    self.assertEqual(terrain_scan.frame.name, "pelvis")
    self.assertEqual(terrain_scan.pattern.size, (1.6, 0.9))
    self.assertEqual(terrain_scan.pattern.resolution, 0.1)
    self.assertEqual(terrain_scan.pattern.x_offset, 0.50)

    self.assertNotIn("depth_image", cfg.observations["policy"].terms)
    self.assertIs(cfg.observations["policy"].terms["height_scan"].func, parkour_mdp.noisy_height_scan)
    self.assertIs(cfg.observations["critic"].terms["height_scan"].func, parkour_mdp.height_scan)
    self.assertIn("scan_noise_alpha", cfg.curriculum)

  def test_g1_terrain_scan_keeps_g1_parkour_terrain_and_velocity_commands(self) -> None:
    scan_cfg = load_env_cfg("Instinct-Parkour-Terrain-Scan-G1-v0")
    depth_cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")

    self.assertEqual(
      tuple(scan_cfg.scene.terrain.terrain_generator.sub_terrains.keys()),
      tuple(depth_cfg.scene.terrain.terrain_generator.sub_terrains.keys()),
    )
    self.assertEqual(
      scan_cfg.scene.terrain.max_init_terrain_level,
      depth_cfg.scene.terrain.max_init_terrain_level,
    )
    self.assertEqual(
      scan_cfg.commands["base_velocity"].velocity_ranges,
      depth_cfg.commands["base_velocity"].velocity_ranges,
    )
    self.assertEqual(
      scan_cfg.commands["base_velocity"].random_velocity_terrain,
      depth_cfg.commands["base_velocity"].random_velocity_terrain,
    )
    self.assertEqual(
      scan_cfg.commands["base_velocity"].rel_standing_envs,
      depth_cfg.commands["base_velocity"].rel_standing_envs,
    )

  def test_g1_no_shoe_tasks_keep_base_foot_offsets_and_log_separately(self) -> None:
    depth_cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-v0")
    scan_cfg = load_env_cfg("Instinct-Parkour-Terrain-Scan-G1-NoShoe-v0")

    for cfg in (depth_cfg, scan_cfg):
      leg_volume_points = next(sensor for sensor in cfg.scene.sensors if sensor.name == "leg_volume_points")
      self.assertEqual(leg_volume_points.points_generator.z_min, -0.04)
      self.assertEqual(leg_volume_points.points_generator.z_max, 0.0)
      self.assertEqual(cfg.rewards["feet_at_plane"].params["height_offset"], 0.035)
      self.assertEqual(
        cfg.rewards["feet_near_edge"].params["foot_points_local"],
        (
          (-0.025, 0.0, -0.04),
          (0.04, 0.0, -0.04),
          (0.12, 0.0, -0.04),
        ),
      )
      self.assertEqual(cfg.rewards["feet_near_edge"].params["foot_point_edge_margins"], (0.03, 0.06, 0.03))
      self.assertEqual(
        cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_height_range,
        (0.05, 0.23),
      )
      self.assertEqual(
        cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range,
        (0.05, 0.23),
      )
      self.assertIn("swing_over_clearance", cfg.rewards)
      self.assertEqual(cfg.rewards["swing_over_clearance"].params["height_offset"], 0.035)
      self.assertEqual(cfg.rewards["feet_air_time"].weight, 0.2)
      self.assertEqual(cfg.rewards["feet_slide"].weight, -0.8)
      self.assertEqual(cfg.rewards["foot_stumble"].weight, -1.0)
      self.assertEqual(getattr(cfg.scene.entities["robot"].spec_fn, "__name__", ""), "get_g1_spec")

    expected_original_proportions = {
      "perlin_rough": 0.05,
      "perlin_rough_stand": 0.05,
      "square_gaps": 0.10,
      "pyramid_stairs": 0.15,
      "pyramid_stairs_high": 0.05,
      "pyramid_stairs_inv": 0.15,
      "pyramid_stairs_inv_high": 0.05,
      "boxes": 0.10,
      "step": 0.10,
      "hf_pyramid_slope_inv": 0.10,
      "hf_pyramid_slope": 0.10,
    }
    depth_terrains = depth_cfg.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(
      {name: terrain.proportion for name, terrain in depth_terrains.items()},
      expected_original_proportions,
    )
    self.assertNotIn("dense_boxes", depth_cfg.commands["base_velocity"].velocity_ranges)
    self.assertEqual(depth_terrains["square_gaps"].gap_distance_range, (0.10, 0.70))
    self.assertIn("step", depth_cfg.commands["base_velocity"].velocity_ranges)
    self.assertIn("hf_pyramid_slope", depth_cfg.commands["base_velocity"].velocity_ranges)
    scan_terrains = scan_cfg.scene.terrain.terrain_generator.sub_terrains
    self.assertNotIn("dense_boxes", scan_terrains)
    self.assertNotIn("dense_boxes", scan_cfg.commands["base_velocity"].velocity_ranges)
    self.assertEqual(
      depth_cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_width,
      (0.27, 0.33),
    )
    self.assertEqual(
      depth_cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_width,
      (0.27, 0.33),
    )
    step_cfg = depth_cfg.scene.terrain.terrain_generator.sub_terrains["step"]
    self.assertEqual(step_cfg.step_height_range, (0.05, 0.45))
    self.assertEqual(step_cfg.platform_length_range, (0.4, 0.8))
    self.assertEqual(step_cfg.platform_start_offset_range, (0.5, 1.2))
    self.assertEqual(step_cfg.surface_pitch_range, (-0.01, 0.01))
    self.assertEqual(step_cfg.ground_pitch_range, (-0.002, 0.002))
    self.assertEqual(type(depth_terrains["square_gaps"]).__name__, "BoxSquareGapTerrainCfg")
    self.assertEqual(type(depth_terrains["pyramid_stairs"]).__name__, "BoxPyramidStairsTerrainCfg")
    self.assertEqual(type(depth_terrains["pyramid_stairs_high"]).__name__, "BoxPyramidStairsTerrainCfg")
    self.assertEqual(type(depth_terrains["pyramid_stairs_inv"]).__name__, "BoxInvertedPyramidStairsTerrainCfg")
    self.assertEqual(
      type(depth_terrains["pyramid_stairs_inv_high"]).__name__,
      "BoxInvertedPyramidStairsTerrainCfg",
    )
    mildly_rough_terrains = ("hf_pyramid_slope_inv", "hf_pyramid_slope")
    for terrain_name in mildly_rough_terrains:
      self.assertEqual(depth_terrains[terrain_name].perlin_cfg.noise_scale, 0.015)
    self.assertEqual(depth_terrains["boxes"].surface_pitch_range, (-0.01, 0.01))
    self.assertEqual(depth_terrains["boxes"].ground_pitch_range, (-0.002, 0.002))
    command_cfg = depth_cfg.commands["base_velocity"]
    self.assertEqual(command_cfg.random_velocity_terrain, ["perlin_rough_stand"])
    self.assertEqual(depth_terrains["perlin_rough_stand"].wall_prob, [0.0, 0.0, 0.0, 0.0])
    self.assertEqual(depth_terrains["perlin_rough"].wall_prob, [0.3, 0.3, 0.3, 0.3])
    self.assertNotIn("hf_pyramid_slope", command_cfg.random_velocity_terrain)
    self.assertNotIn("hf_pyramid_slope_inv", command_cfg.random_velocity_terrain)
    self.assertEqual(scan_cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_width, 0.35)
    self.assertEqual(scan_cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_width, 0.35)
    self.assertEqual(depth_cfg.rewards["feet_near_edge"].weight, 0.0)
    self.assertEqual(depth_cfg.rewards["volume_points_penetration"].weight, 0.0)
    self.assertEqual(depth_cfg.rewards["swing_over_clearance"].weight, 0.0)
    self.assertEqual(depth_cfg.rewards["swing_over_clearance"].params["max_clearance"], 0.25)
    expected_behavior_weights = {
      "dont_wait": -0.5,
      "stand_still": -0.3,
      "feet_flat_ori": -0.6,
      "feet_at_plane": -0.5,
    }
    for reward_name, expected_weight in expected_behavior_weights.items():
      self.assertEqual(depth_cfg.rewards[reward_name].weight, expected_weight)
    self.assertEqual(depth_cfg.rewards["stand_still"].params["offset"], 4.0)
    self.assertNotIn("swing_min_clearance", depth_cfg.rewards)
    self.assertEqual(depth_cfg.rewards["feet_close_xy"].params["threshold"], 0.12)
    self.assertNotIn("signed_distance", depth_cfg.rewards["feet_close_xy"].params)
    self.assertIn("swing_min_clearance", scan_cfg.rewards)
    self.assertEqual(scan_cfg.rewards["feet_close_xy"].params["threshold"], 0.14)
    self.assertTrue(scan_cfg.rewards["feet_close_xy"].params["signed_distance"])
    upstairs_reward = depth_cfg.rewards["upstairs_one_step_progress"]
    self.assertIs(upstairs_reward.func, parkour_mdp.touchdown_stride_progress)
    self.assertEqual(upstairs_reward.weight, 1.0)
    self.assertEqual(upstairs_reward.params["terrain_names"], ("pyramid_stairs",))
    self.assertEqual(upstairs_reward.params["min_stride"], 0.20)
    self.assertEqual(upstairs_reward.params["target_stride"], 0.27)
    self.assertEqual(upstairs_reward.params["plateau_max_stride"], 0.38)
    self.assertEqual(upstairs_reward.params["max_stride"], 0.45)
    self.assertNotIn("downstairs_one_step_progress", depth_cfg.rewards)
    self.assertNotIn("upstairs_one_step_progress", scan_cfg.rewards)

    self.assertEqual(load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-v0").experiment_name, "g1_parkour_no_shoe")
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Terrain-Scan-G1-NoShoe-v0").experiment_name,
      "g1_terrain_scan_parkour_no_shoe",
    )

  def test_g1_no_shoe_edge_curriculum_starts_disabled_and_ramps_to_mild_penalties(self) -> None:
    task_id = "Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0"
    cfg = load_env_cfg(task_id)
    play_cfg = load_env_cfg(task_id, play=True)
    self.assertEqual(cfg.rewards["feet_near_edge"].weight, -0.1)
    self.assertEqual(cfg.rewards["volume_points_penetration"].weight, -1.0)
    self.assertEqual(cfg.rewards["feet_near_edge"].params["curriculum_start_step"], 192_000)
    self.assertEqual(cfg.rewards["volume_points_penetration"].params["curriculum_start_step"], 192_000)
    self.assertEqual(cfg.rewards["feet_near_edge"].params["curriculum_end_step"], 432_000)
    self.assertEqual(cfg.rewards["volume_points_penetration"].params["curriculum_end_step"], 432_000)
    self.assertEqual(cfg.rewards["feet_near_edge"].params["curriculum_command_name"], "base_velocity")
    self.assertEqual(cfg.rewards["volume_points_penetration"].params["curriculum_command_name"], "base_velocity")
    self.assertEqual(
      cfg.rewards["feet_near_edge"].params["curriculum_terrain_names"],
      ("pyramid_stairs", "pyramid_stairs_inv"),
    )
    self.assertEqual(
      cfg.rewards["volume_points_penetration"].params["curriculum_terrain_names"],
      ("pyramid_stairs", "pyramid_stairs_inv"),
    )
    self.assertEqual(
      cfg.rewards["feet_near_edge"].params["terrain_weight_scales"],
      {"pyramid_stairs_inv": 2.0},
    )
    self.assertEqual(
      cfg.rewards["volume_points_penetration"].params["terrain_weight_scales"],
      {"pyramid_stairs_inv": 2.0},
    )
    self.assertNotIn("upstairs_one_step_progress", cfg.rewards)
    self.assertNotIn("downstairs_one_step_progress", cfg.rewards)
    self.assertEqual(cfg.rewards["foot_stumble"].weight, -1.0)
    self.assertEqual(cfg.rewards["swing_min_clearance"].weight, 0.0)
    for reward_name in ("foot_stumble", "feet_near_edge"):
      params = cfg.rewards[reward_name].params
      self.assertEqual(params["stair_contact_sensor_name"], "stair_foot_contacts")
      self.assertEqual(params["stair_terrain_names"], ("pyramid_stairs", "pyramid_stairs_inv"))
    stair_sensor = next(sensor for sensor in play_cfg.scene.sensors if sensor.name == "stair_foot_contacts")
    self.assertEqual(stair_sensor.secondary.pattern, "terrain")
    self.assertFalse(stair_sensor.global_frame)
    self.assertEqual(cfg.rewards["feet_slide"].weight, -0.8)
    self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_width, (0.27, 0.33))
    self.assertEqual(
      cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_width,
      (0.27, 0.33),
    )
    gap_termination = cfg.terminations["gap_ankle_below_ground"]
    self.assertIs(gap_termination.func, parkour_mdp.gap_ankle_below_ground)
    self.assertEqual(gap_termination.params["command_name"], "base_velocity")
    self.assertEqual(
      gap_termination.params["asset_cfg"].body_names,
      ("left_ankle_roll_link", "right_ankle_roll_link"),
    )
    play_terrain_cfg = play_cfg.scene.terrain.terrain_generator
    self.assertEqual(play_cfg.scene.num_envs, 55)
    self.assertEqual(play_terrain_cfg.num_rows, 5)
    self.assertEqual(play_terrain_cfg.num_cols, 11)
    self.assertEqual(
      tuple(play_terrain_cfg.sub_terrains),
      (
        "perlin_rough",
        "perlin_rough_stand",
        "square_gaps",
        "pyramid_stairs",
        "pyramid_stairs_high",
        "pyramid_stairs_inv",
        "pyramid_stairs_inv_high",
        "boxes",
        "hf_pyramid_slope_inv",
        "step",
        "hf_pyramid_slope",
      ),
    )
    for terrain_cfg in play_terrain_cfg.sub_terrains.values():
      self.assertAlmostEqual(terrain_cfg.proportion, 1.0 / 11.0)
    self.assertEqual(
      load_instinct_rl_cfg(task_id).experiment_name,
      "g1_parkour_no_shoe_edge_curriculum",
    )
    self.assertEqual(load_instinct_rl_cfg(task_id).max_iterations, 28_000)

  def test_g1_edge_curriculum_aligns_training_but_preserves_foot_geometry(self) -> None:
    no_shoe = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0")
    shoe = load_env_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0")
    self.assertEqual(shoe.scene.terrain.virtual_obstacles["edges"].cylinder_radius, 0.05)
    self.assertEqual(no_shoe.scene.terrain.virtual_obstacles["edges"].cylinder_radius, 0.05)

    no_shoe_terrains = no_shoe.scene.terrain.terrain_generator.sub_terrains
    shoe_terrains = shoe.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(tuple(shoe_terrains), tuple(no_shoe_terrains))
    for terrain_name in no_shoe_terrains:
      self.assertEqual(shoe_terrains[terrain_name].proportion, no_shoe_terrains[terrain_name].proportion)
    for terrain_name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
      self.assertEqual(shoe_terrains[terrain_name].slope_range, (0.0, math.tan(math.radians(25.0))))
      self.assertEqual(no_shoe_terrains[terrain_name], shoe_terrains[terrain_name])
    self.assertEqual(shoe.commands["base_velocity"].velocity_ranges, no_shoe.commands["base_velocity"].velocity_ranges)
    self.assertEqual(set(shoe.rewards), set(no_shoe.rewards))
    for reward_name in no_shoe.rewards:
      if reward_name not in ("feet_near_edge", "volume_points_penetration", "swing_min_clearance"):
        self.assertEqual(shoe.rewards[reward_name].weight, no_shoe.rewards[reward_name].weight)
    self.assertNotIn("stair_foot_contacts", {sensor.name for sensor in shoe.scene.sensors})
    self.assertNotIn("stair_contact_sensor_name", shoe.rewards["foot_stumble"].params)
    self.assertNotIn("stair_contact_sensor_name", shoe.rewards["feet_near_edge"].params)
    self.assertEqual(shoe.rewards["stand_still"].params["joint_velocity_scale"], 2.0)
    self.assertEqual(shoe.rewards["stand_still"].params["feet_airborne_scale"], 2.0)
    self.assertEqual(no_shoe.rewards["stand_still"], shoe.rewards["stand_still"])
    self.assertEqual(
      shoe.rewards["feet_flat_ori"].params["surface_normal_terrain_names"],
      ("hf_pyramid_slope", "hf_pyramid_slope_inv"),
    )
    self.assertEqual(
      shoe.rewards["feet_flat_ori"].params["height_sensor_names"],
      ("left_height_scanner", "right_height_scanner"),
    )
    self.assertEqual(no_shoe.rewards["feet_flat_ori"], shoe.rewards["feet_flat_ori"])
    self.assertEqual(no_shoe.commands, shoe.commands)
    self.assertEqual(no_shoe.actions, shoe.actions)

    self.assertEqual(getattr(shoe.scene.entities["robot"].spec_fn, "__name__", ""), "_parkour_g1_with_shoe_spec")
    self.assertEqual(getattr(no_shoe.scene.entities["robot"].spec_fn, "__name__", ""), "get_g1_spec")
    shoe_volume = next(sensor for sensor in shoe.scene.sensors if sensor.name == "leg_volume_points")
    self.assertEqual((shoe_volume.points_generator.x_min, shoe_volume.points_generator.x_max), (-0.06, 0.12))
    points = shoe_volume.points_generator.func(shoe_volume.points_generator)
    self.assertEqual(points.shape, (100, 3))
    self.assertAlmostEqual(points[:, 0].min().item(), -0.06, places=6)
    self.assertAlmostEqual(points[:, 0].max().item(), 0.12, places=6)
    self.assertEqual((shoe_volume.points_generator.z_min, shoe_volume.points_generator.z_max), (-0.063, -0.023))
    self.assertEqual(shoe.rewards["feet_at_plane"].params["height_offset"], 0.058)
    self.assertEqual(shoe.rewards["feet_near_edge"].params["foot_points_local"][0][2], -0.058)
    no_shoe_volume = next(sensor for sensor in no_shoe.scene.sensors if sensor.name == "leg_volume_points")
    self.assertEqual(no_shoe_volume.points_generator.x_min, -0.025)
    self.assertEqual((no_shoe_volume.points_generator.z_min, no_shoe_volume.points_generator.z_max), (-0.04, 0.0))
    self.assertEqual(no_shoe.rewards["feet_at_plane"].params["height_offset"], 0.035)
    self.assertEqual(no_shoe.rewards["feet_near_edge"].params["foot_points_local"][0][2], -0.04)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0").experiment_name,
      "g1_parkour_shoe_edge_curriculum",
    )
    self.assertEqual(load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0").max_iterations, 28_000)

  def test_g1_no_shoe_ablate_expands_only_base_commands_and_pushes(self) -> None:
    baseline = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-v0")
    ablate = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0")
    play = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0", play=True)
    command = ablate.commands["base_velocity"]

    baseline_terrains = baseline.scene.terrain.terrain_generator.sub_terrains
    ablate_terrains = ablate.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(baseline_terrains["perlin_rough"].wall_prob, [0.3, 0.3, 0.3, 0.3])
    self.assertEqual(ablate_terrains["perlin_rough"].wall_prob, [0.0, 0.0, 0.0, 0.0])
    self.assertEqual(ablate_terrains["perlin_rough_stand"].wall_prob, [0.0, 0.0, 0.0, 0.0])
    self.assertEqual(ablate_terrains["hf_pyramid_slope_inv"].wall_prob, [0.3, 0.3, 0.3, 0.3])
    self.assertEqual(baseline.commands["base_velocity"].rel_standing_envs, 0.15)
    self.assertEqual(command.rel_standing_envs, 0.10)
    self.assertEqual(command.ranges.lin_vel_x, (-0.3, 1.2))
    self.assertEqual(command.ranges.lin_vel_y, (-0.25, 0.25))
    self.assertEqual(command.ranges.ang_vel_z, (-1.0, 1.0))
    self.assertEqual(command.random_velocity_terrain, ["perlin_rough"])
    self.assertEqual(command.turning_velocity_terrain, ["perlin_rough_stand"])
    self.assertEqual(command.turning_ang_vel_abs_range, (0.15, 0.8))
    self.assertTrue(command.standing_overrides_random_velocity)
    self.assertEqual(command.random_ang_vel_deadband, 0.0)
    for terrain_name in (
      "square_gaps",
      "pyramid_stairs",
      "pyramid_stairs_inv",
      "boxes",
      "hf_pyramid_slope_inv",
    ):
      self.assertEqual(
        command.velocity_ranges[terrain_name],
        baseline.commands["base_velocity"].velocity_ranges[terrain_name],
      )

    push = ablate.events["push_robot"]
    self.assertEqual(push.interval_range_s, (4.0, 8.0))
    self.assertEqual(push.params["velocity_range"]["x"], (-0.2, 0.2))
    self.assertEqual(push.params["velocity_range"]["y"], (-0.35, 0.35))
    self.assertEqual(push.params["velocity_range"]["yaw"], (-0.3, 0.3))
    self.assertTrue(push.params["random_velocity_terrains_only"])
    self.assertEqual(push.params["additional_terrain_names"], ("boxes", "hf_pyramid_slope_inv"))
    self.assertNotIn("push_robot", baseline.events)
    self.assertNotIn("push_robot", play.events)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0").experiment_name,
      "g1_parkour_noshoe_ablate",
    )

  def test_g1_no_shoe_ablate_samples_disjoint_base_commands(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0")
    terrain_cfg = cfg.scene.terrain.terrain_generator
    num_cols = terrain_cfg.num_cols

    class FakeScene(dict):
      def __init__(self, robot, terrain):
        super().__init__(robot=robot, terrain=terrain)
        self.terrain = terrain

    robot_data = SimpleNamespace(
      root_link_pos_w=torch.zeros(num_cols, 3),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(num_cols, 1),
      heading_w=torch.zeros(num_cols),
    )
    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=terrain_cfg),
      terrain_types=torch.arange(num_cols),
      terrain_levels=torch.zeros(num_cols, dtype=torch.long),
      flat_patches={"target": torch.zeros(1, num_cols, 1, 3)},
    )
    env = SimpleNamespace(
      num_envs=num_cols,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(SimpleNamespace(data=robot_data), terrain),
    )
    command = PoseVelocityCommand(cfg.commands["base_velocity"], env)
    env_ids = torch.arange(num_cols)
    command.cfg.rel_standing_envs = 0.0
    torch.manual_seed(7)
    command._resample_command(env_ids)
    command._update_command()

    self.assertFalse(torch.any(command.random_velocity_indices & command.turning_velocity_indices))
    random_commands = command.command[command.random_velocity_indices]
    turning_commands = command.command[command.turning_velocity_indices]
    self.assertGreater(len(random_commands), 0)
    self.assertGreater(len(turning_commands), 0)
    self.assertTrue(torch.all((random_commands[:, 0] >= -0.3) & (random_commands[:, 0] <= 1.2)))
    self.assertTrue(torch.all((random_commands[:, 1] >= -0.25) & (random_commands[:, 1] <= 0.25)))
    self.assertTrue(torch.all(torch.abs(random_commands[:, 2]) <= 1.0))
    torch.testing.assert_close(turning_commands[:, :2], torch.zeros_like(turning_commands[:, :2]))
    self.assertTrue(torch.all(torch.abs(turning_commands[:, 2]) >= 0.15))
    self.assertTrue(torch.all(torch.abs(turning_commands[:, 2]) <= 0.8))

    standing_id = torch.where(command.random_velocity_indices | command.turning_velocity_indices)[0][0]
    command.is_standing_env[standing_id] = True
    command._update_command()
    torch.testing.assert_close(command.command[standing_id], torch.zeros(3))

  def test_g1_no_shoe_step_robust_configures_commands_rewards_and_logging(self) -> None:
    ablate = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Ablate-v0")
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0")
    play = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0", play=True)
    command = cfg.commands["base_velocity"]

    train_terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    play_terrains = play.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(train_terrains["pyramid_stairs"].proportion, 0.15)
    self.assertEqual(train_terrains["pyramid_stairs_high"].proportion, 0.05)
    self.assertEqual(train_terrains["pyramid_stairs_inv"].proportion, 0.15)
    self.assertEqual(train_terrains["pyramid_stairs_inv_high"].proportion, 0.05)
    self.assertEqual(play_terrains["pyramid_stairs"].proportion, 0.10)
    self.assertEqual(play_terrains["pyramid_stairs_high"].proportion, 0.10)
    self.assertEqual(play_terrains["pyramid_stairs_inv"].proportion, 0.10)
    self.assertEqual(play_terrains["pyramid_stairs_inv_high"].proportion, 0.10)

    self.assertEqual(command.rel_standing_envs, 0.10)
    self.assertEqual(command.random_velocity_terrain, ["perlin_rough", "perlin_rough_stand"])
    self.assertIsNone(command.turning_velocity_terrain)
    self.assertEqual(command.random_lin_vel_deadband, 0.15)
    self.assertEqual(command.random_ang_vel_deadband, 0.5)
    self.assertTrue(command.standing_overrides_random_velocity)
    self.assertEqual(
      command.random_velocity_ranges["perlin_rough"],
      {
        "lin_vel_x": (-0.3, 1.2),
        "lin_vel_y": (-0.25, 0.25),
        "ang_vel_z": (-1.0, 1.0),
      },
    )
    self.assertEqual(
      command.random_velocity_ranges["perlin_rough_stand"],
      {
        "lin_vel_x": (0.0, 0.0),
        "lin_vel_y": (0.0, 0.0),
        "ang_vel_z": (-1.0, 1.0),
      },
    )
    self.assertEqual(cfg.rewards["dont_wait"].weight, -0.5)
    self.assertEqual(cfg.rewards["feet_flat_ori"].weight, -0.6)
    self.assertEqual(cfg.rewards["feet_at_plane"].weight, -0.5)
    self.assertEqual(cfg.rewards["swing_over_clearance"].weight, 0.0)
    self.assertEqual(cfg.rewards["swing_min_clearance"].weight, 0.0)
    self.assertEqual(ablate.rewards["dont_wait"].weight, -1.0)
    self.assertEqual(ablate.rewards["feet_flat_ori"].weight, -0.8)
    self.assertEqual(ablate.rewards["feet_at_plane"].weight, -0.35)
    self.assertNotIn("push_robot", play.events)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0").experiment_name,
      "g1_parkour_noshoe_step_robust",
    )

  def test_g1_no_shoe_stride_adds_only_stair_stride_reward(self) -> None:
    baseline = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0")
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Stride-v0")
    reward = cfg.rewards["touchdown_stride_progress"]

    self.assertNotIn("touchdown_stride_progress", baseline.rewards)
    self.assertEqual(tuple(cfg.rewards)[:-1], tuple(baseline.rewards))
    self.assertEqual(cfg.rewards["volume_points_penetration"].weight, -2.0)
    self.assertEqual(cfg.rewards["feet_slide"].weight, -0.4)
    self.assertEqual(cfg.rewards["foot_stumble"].weight, -0.5)
    self.assertEqual(cfg.rewards["joint_deviation_hip"].weight, -0.25)
    self.assertEqual(cfg.rewards["dof_acc_l2"].weight, -6.25e-8)
    self.assertEqual(cfg.rewards["dof_vel_l2"].weight, -5.0e-5)
    self.assertEqual(cfg.rewards["action_rate_l2"].weight, -0.0025)
    self.assertEqual(cfg.rewards["feet_flat_ori"].weight, -0.3)
    self.assertEqual(cfg.rewards["feet_at_plane"].weight, -0.25)
    self.assertIs(reward.func, parkour_mdp.touchdown_stride_progress)
    self.assertEqual(reward.weight, 0.3)
    self.assertEqual(reward.params["terrain_names"], ("pyramid_stairs", "pyramid_stairs_inv"))
    self.assertEqual(reward.params["command_threshold"], 0.3)
    self.assertEqual(reward.params["min_stride"], 0.25)
    self.assertEqual(reward.params["target_stride"], 0.35)
    self.assertEqual(reward.params["max_stride"], 0.50)
    self.assertEqual(reward.params["min_height_change"], 0.03)
    self.assertEqual(reward.params["same_step_penalty"], 0.25)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Stride-v0").experiment_name,
      "g1_parkour_noshoe_stride",
    )

  def test_g1_shoe_stride_matches_no_shoe_task_settings_but_keeps_shoe_geometry(self) -> None:
    no_shoe = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-Stride-v0")
    shoe = load_env_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-Stride-v0")

    no_shoe_terrains = no_shoe.scene.terrain.terrain_generator.sub_terrains
    shoe_terrains = shoe.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(tuple(shoe_terrains), tuple(no_shoe_terrains))
    for terrain_name in shoe_terrains:
      self.assertEqual(shoe_terrains[terrain_name], no_shoe_terrains[terrain_name])
    self.assertEqual(shoe.commands["base_velocity"], no_shoe.commands["base_velocity"])
    self.assertEqual(tuple(shoe.events), tuple(no_shoe.events))
    for reward_name in no_shoe.rewards:
      self.assertEqual(shoe.rewards[reward_name].weight, no_shoe.rewards[reward_name].weight)

    self.assertEqual(getattr(no_shoe.scene.entities["robot"].spec_fn, "__name__", ""), "get_g1_spec")
    self.assertEqual(
      getattr(shoe.scene.entities["robot"].spec_fn, "__name__", ""),
      "_parkour_g1_with_shoe_spec",
    )
    no_shoe_volume = next(sensor for sensor in no_shoe.scene.sensors if sensor.name == "leg_volume_points")
    shoe_volume = next(sensor for sensor in shoe.scene.sensors if sensor.name == "leg_volume_points")
    self.assertEqual((no_shoe_volume.points_generator.z_min, no_shoe_volume.points_generator.z_max), (-0.04, 0.0))
    self.assertEqual((shoe_volume.points_generator.z_min, shoe_volume.points_generator.z_max), (-0.063, -0.023))
    self.assertEqual(no_shoe.rewards["feet_at_plane"].params["height_offset"], 0.035)
    self.assertEqual(shoe.rewards["feet_at_plane"].params["height_offset"], 0.058)
    self.assertEqual(no_shoe.rewards["feet_near_edge"].params["foot_points_local"][0][2], -0.04)
    self.assertEqual(shoe.rewards["feet_near_edge"].params["foot_points_local"][0][2], -0.058)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-Stride-v0").experiment_name,
      "g1_parkour_shoe_stride",
    )

  def test_g1_shoe_original_matches_historical_parameters_with_edge_rewards_disabled(self) -> None:
    base = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")
    original = load_env_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-Original-v0")

    original_terrains = original.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(original_terrains["pyramid_stairs"].step_width, 0.35)
    self.assertEqual(original_terrains["pyramid_stairs_inv"].step_width, 0.35)
    self.assertEqual(base.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs"].step_width, (0.33, 0.35))

    expected_weights = {
      "dont_wait": -0.5,
      "stand_still": -0.3,
      "volume_points_penetration": 0.0,
      "feet_air_time": 0.2,
      "feet_slide": -0.8,
      "foot_stumble": -1.0,
      "feet_flat_ori": -0.6,
      "feet_at_plane": -0.5,
      "feet_near_edge": 0.0,
      "swing_over_clearance": 0.0,
    }
    for reward_name, expected_weight in expected_weights.items():
      self.assertEqual(original.rewards[reward_name].weight, expected_weight)
    self.assertEqual(original.rewards["stand_still"].params["offset"], 4.0)
    self.assertEqual(
      original.rewards["feet_near_edge"].params["foot_point_edge_margins"],
      (0.05, 0.12, 0.05),
    )
    self.assertEqual(original.rewards["swing_over_clearance"].params["max_clearance"], 0.25)
    self.assertNotIn("swing_min_clearance", original.rewards)
    upstairs_reward = original.rewards["upstairs_one_step_progress"]
    self.assertIs(upstairs_reward.func, parkour_mdp.touchdown_stride_progress)
    self.assertEqual(upstairs_reward.weight, 1.0)
    self.assertEqual(upstairs_reward.params["terrain_names"], ("pyramid_stairs",))
    self.assertEqual(upstairs_reward.params["command_threshold"], 0.3)
    self.assertEqual(upstairs_reward.params["min_stride"], 0.25)
    self.assertEqual(upstairs_reward.params["target_stride"], 0.35)
    self.assertEqual(upstairs_reward.params["max_stride"], 0.50)
    self.assertEqual(upstairs_reward.params["min_height_change"], 0.03)
    self.assertEqual(upstairs_reward.params["same_step_penalty"], 0.25)

    command = original.commands["base_velocity"]
    self.assertEqual(command.rel_standing_envs, 0.05)
    self.assertEqual(command.random_velocity_terrain, ["perlin_rough_stand"])
    self.assertIsNone(command.random_velocity_ranges)
    self.assertIsNone(command.turning_velocity_terrain)
    self.assertEqual(command.turning_ang_vel_abs_range, (0.0, 0.0))
    self.assertFalse(command.standing_overrides_random_velocity)
    self.assertEqual(command.random_ang_vel_deadband, 0.5)
    self.assertEqual(command.random_lin_vel_deadband, 0.0)
    self.assertNotIn("push_robot", original.events)
    self.assertEqual(
      load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Shoe-Original-v0").experiment_name,
      "g1_parkour_shoe_original",
    )

  def test_g1_hybrid_student_uses_two_fixed_teachers_and_attention_policy(self) -> None:
    task_id = "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0"
    cfg = load_instinct_rl_cfg(task_id)
    self.assertEqual(cfg.experiment_name, "g1_parkour_hybrid_student")
    self.assertEqual(cfg.policy.class_name, "instinct_mj.rl.hybrid_student:HybridDepthStudent")
    self.assertEqual(cfg.algorithm.class_name, "instinct_mj.rl.hybrid_student:HybridTeacherPPO")
    self.assertEqual(cfg.algorithm.blind_teacher_checkpoint.split("/")[-1], "model_35000.pt")
    self.assertEqual(cfg.algorithm.depth_teacher_checkpoint.split("/")[-1], "model_44000.pt")
    self.assertFalse(cfg.algorithm.blind_teacher_checkpoint.startswith("/"))
    self.assertFalse(cfg.algorithm.depth_teacher_checkpoint.startswith("/"))
    self.assertEqual(
      cfg.algorithm.student_initialization_checkpoint,
      cfg.algorithm.blind_teacher_checkpoint,
    )
    self.assertEqual(set(cfg.normalizers), {"policy", "critic"})
    self.assertEqual(cfg.algorithm.blind_distillation_coef, 0.25)
    self.assertEqual(cfg.algorithm.depth_distillation_coef, 1.0)
    self.assertEqual(cfg.algorithm.blind_distillation_final_coef, 0.25)
    self.assertEqual(cfg.algorithm.depth_distillation_final_coef, 0.25)
    self.assertEqual(cfg.algorithm.distillation_decay_start_iteration, 10_000)
    self.assertEqual(cfg.algorithm.distillation_decay_end_iteration, 15_000)
    self.assertEqual(cfg.algorithm.attention_off_coef, 0.05)
    self.assertEqual(cfg.algorithm.attention_on_coef, 1.0)
    self.assertEqual(cfg.algorithm.attention_sparsity_coef, 0.0)
    self.assertEqual(cfg.algorithm.attention_min_visual_mass, 0.3)
    self.assertEqual(cfg.algorithm.disagreement_action_dim, 15)
    self.assertEqual(cfg.algorithm.disagreement_start_ratio, 1.0)
    self.assertEqual(cfg.algorithm.disagreement_full_ratio, 2.0)
    self.assertEqual(cfg.algorithm.disagreement_ema_decay, 0.99)
    self.assertEqual(cfg.algorithm.critical_importance_max, 4.0)
    self.assertTrue(cfg.algorithm.terrain_balanced_distillation)
    self.assertEqual(cfg.algorithm.command_curriculum_name, "base_velocity")
    self.assertEqual(cfg.algorithm.command_curriculum_start_iteration, 0)
    self.assertEqual(cfg.algorithm.command_curriculum_end_iteration, 0)
    self.assertEqual(
      cfg.algorithm.command_curriculum_initial_ranges["perlin_rough"],
      {
        "lin_vel_x": (-1.5, 3.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_z": (-1.5707963267948966, 1.5707963267948966),
      },
    )
    self.assertEqual(
      cfg.algorithm.command_curriculum_final_ranges["perlin_rough"],
      {
        "lin_vel_x": (-1.5, 3.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_z": (-1.5707963267948966, 1.5707963267948966),
      },
    )

    env_cfg = load_env_cfg(task_id)
    self.assertTrue(env_cfg.commands["base_velocity"].route_state_enabled)
    command_cfg = env_cfg.commands["base_velocity"]
    rough_command_range = {
      "lin_vel_x": (-1.5, 3.0),
      "lin_vel_y": (-1.0, 1.0),
      "ang_vel_z": (-1.5707963267948966, 1.5707963267948966),
    }
    standing_command_range = {
      "lin_vel_x": (0.0, 0.0),
      "lin_vel_y": (0.0, 0.0),
      "ang_vel_z": (-1.0, 1.0),
    }
    self.assertEqual(command_cfg.rel_standing_envs, 0.10)
    self.assertEqual(command_cfg.resampling_time_range, (8.0, 12.0))
    self.assertEqual(command_cfg.random_velocity_ranges["perlin_rough"], rough_command_range)
    self.assertEqual(command_cfg.random_velocity_ranges["perlin_rough_stand"], standing_command_range)
    self.assertIsNone(command_cfg.random_velocity_rel_standing_envs)
    self.assertIsNone(command_cfg.random_velocity_resampling_time_range)
    self.assertEqual(command_cfg.random_lin_vel_deadband, 0.15)
    self.assertEqual(command_cfg.random_ang_vel_deadband, 0.5)
    monitor_cfg = env_cfg.monitors["parkour"]
    self.assertEqual(
      monitor_cfg.params["fall_termination_names"],
      ("base_contact", "bad_orientation", "root_height", "gap_ankle_below_ground"),
    )
    self.assertEqual(monitor_cfg.params["illegal_contact_termination_names"], ("base_contact",))
    self.assertTrue(monitor_cfg.params["exclude_recovery"])

  def test_hybrid_gap_ankle_termination_is_active_in_train_and_play(self) -> None:
    task_id = "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0"
    agent_cfg = load_instinct_rl_cfg(task_id)
    self.assertEqual(agent_cfg.algorithm.depth_teacher_episode_fraction, 0.25)
    self.assertEqual(agent_cfg.algorithm.temporal_distillation_coef, 0.10)
    self.assertEqual(agent_cfg.algorithm.dagger_replay_capacity, 8192)
    self.assertEqual(agent_cfg.algorithm.dagger_replay_samples_per_iteration, 1024)
    self.assertEqual(agent_cfg.algorithm.dagger_replay_batch_fraction, 0.10)
    self.assertEqual(agent_cfg.algorithm.dagger_replay_loss_coef, 0.10)
    for play in (False, True):
      cfg = load_env_cfg(task_id, play=play)
      term = cfg.terminations["gap_ankle_below_ground"]
      self.assertIs(term.func, parkour_mdp.gap_ankle_below_ground)
      self.assertFalse(term.time_out)
      self.assertEqual(term.params["command_name"], "base_velocity")
      self.assertEqual(
        term.params["asset_cfg"].body_names,
        ("left_ankle_roll_link", "right_ankle_roll_link"),
      )
      self.assertIn("gap_ankle_below_ground", cfg.monitors["parkour"].params["fall_termination_names"])

  def test_gap_ankle_termination_uses_platform_height_only_on_gap(self) -> None:
    class FakeScene(dict):
      def __init__(self, robot, terrain):
        super().__init__(robot=robot)
        self.terrain = terrain

    ankle_positions = torch.zeros(4, 2, 3)
    ankle_positions[:, :, 2] = torch.tensor(
      [[0.02, -0.01], [-0.20, 0.03], [0.10, 0.25], [0.15, 0.09]]
    )
    terrain = SimpleNamespace(
      env_origins=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.10], [0.0, 0.0, 0.10]])
    )
    robot = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=ankle_positions))
    command = SimpleNamespace(terrain_name_indices={"square_gaps": torch.tensor([True, False, True, True])})
    env = SimpleNamespace(
      scene=FakeScene(robot, terrain),
      command_manager=SimpleNamespace(get_term=lambda name: command),
    )
    result = parkour_mdp.gap_ankle_below_ground(
      env, command_name="base_velocity", asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1))
    )
    torch.testing.assert_close(result, torch.tensor([True, False, False, True]))

  def test_hybrid_rough_commands_use_stable_ranges_and_global_interval(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0")
    terrain_cfg = cfg.scene.terrain.terrain_generator
    num_cols = terrain_cfg.num_cols

    class FakeScene(dict):
      def __init__(self, robot, terrain):
        super().__init__(robot=robot, terrain=terrain)
        self.terrain = terrain

    robot_data = SimpleNamespace(
      root_link_pos_w=torch.zeros(num_cols, 3),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(num_cols, 1),
      heading_w=torch.zeros(num_cols),
    )
    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=terrain_cfg),
      terrain_types=torch.arange(num_cols),
      terrain_levels=torch.zeros(num_cols, dtype=torch.long),
      flat_patches={"target": torch.zeros(1, num_cols, 1, 3)},
    )
    env = SimpleNamespace(
      num_envs=num_cols,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(SimpleNamespace(data=robot_data), terrain),
    )
    command = PoseVelocityCommand(cfg.commands["base_velocity"], env)

    torch.manual_seed(17)
    command._resample(torch.arange(num_cols))

    rough_mask = command.random_velocity_indices
    self.assertTrue(torch.all((command.time_left >= 8.0) & (command.time_left <= 12.0)))
    self.assertTrue(torch.all(command.random_lin_vel_x[rough_mask] >= -0.3))
    self.assertTrue(torch.all(command.random_lin_vel_x[rough_mask] <= 1.2))
    self.assertTrue(torch.all(command.random_lin_vel_y[rough_mask] >= -0.25))
    self.assertTrue(torch.all(command.random_lin_vel_y[rough_mask] <= 0.25))
    self.assertTrue(torch.all(torch.abs(command.random_ang_vel_z[rough_mask]) <= 1.0))

  def test_hybrid_command_curriculum_expands_only_perlin_rough(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.command_curriculum_name = "base_velocity"
    algorithm.command_curriculum_start_iteration = 15_000
    algorithm.command_curriculum_end_iteration = 25_000
    algorithm.command_curriculum_initial_ranges = {
      "perlin_rough": {
        "lin_vel_x": (-0.3, 1.2),
        "lin_vel_y": (-0.25, 0.25),
        "ang_vel_z": (-1.0, 1.0),
      },
    }
    algorithm.command_curriculum_final_ranges = {
      "perlin_rough": {
        "lin_vel_x": (-0.6, 1.8),
        "lin_vel_y": (-0.5, 0.5),
        "ang_vel_z": (-1.2, 1.2),
      },
    }
    rough_mask = torch.tensor([True, True, False, False])
    command = SimpleNamespace(
      random_lin_vel_x_range=torch.full((4, 2), 7.0),
      random_lin_vel_y_range=torch.full((4, 2), 7.0),
      random_ang_vel_z_range=torch.full((4, 2), 7.0),
      terrain_name_indices={"perlin_rough": rough_mask},
      cfg=SimpleNamespace(
        random_velocity_ranges={
          "perlin_rough": {
            "lin_vel_x": (-0.3, 1.2),
            "lin_vel_y": (-0.25, 0.25),
            "ang_vel_z": (-1.0, 1.0),
          },
        },
      ),
    )
    algorithm.env = SimpleNamespace(
      unwrapped=SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: command),
      ),
    )

    metrics = algorithm._update_command_curriculum(20_000)

    self.assertEqual(metrics["hybrid_command_curriculum_progress"], 0.5)
    torch.testing.assert_close(
      command.random_lin_vel_x_range[rough_mask],
      torch.tensor([[-0.45, 1.5], [-0.45, 1.5]]),
    )
    torch.testing.assert_close(
      command.random_lin_vel_y_range[rough_mask],
      torch.tensor([[-0.375, 0.375], [-0.375, 0.375]]),
    )
    torch.testing.assert_close(
      command.random_ang_vel_z_range[rough_mask],
      torch.tensor([[-1.1, 1.1], [-1.1, 1.1]]),
    )
    torch.testing.assert_close(command.random_lin_vel_x_range[~rough_mask], torch.full((2, 2), 7.0))

    algorithm._update_command_curriculum(25_000)
    torch.testing.assert_close(
      command.random_lin_vel_x_range[rough_mask],
      torch.tensor([[-0.6, 1.8], [-0.6, 1.8]]),
    )

  def test_parkour_monitor_excludes_non_route_episodes_and_aggregates_g1_falls(self) -> None:
    termination_values = {
      "base_contact": torch.tensor([True, False, False, False]),
      "bad_orientation": torch.tensor([False, True, False, False]),
      "root_height": torch.tensor([False, False, True, False]),
    }
    termination_manager = SimpleNamespace(
      active_terms=tuple(termination_values),
      get_term=lambda name: termination_values[name],
      _recovery_env_mask=torch.tensor([False, False, False, True]),
    )
    command = SimpleNamespace(
      is_standing_env=torch.tensor([False, True, False, False]),
      random_velocity_indices=torch.tensor([False, False, True, False]),
      goal_success=torch.tensor([True, False, False, False]),
      initial_goal_distance=torch.ones(4),
      goal_distance=torch.zeros(4),
      max_forward_progress=torch.ones(4),
      stall_steps=torch.zeros(4),
      command_active_steps=torch.ones(4),
      success_time=torch.ones(4),
    )
    monitor = object.__new__(parkour_mdp.ParkourRouteMonitorTerm)
    monitor._env = SimpleNamespace(
      num_envs=4,
      device="cpu",
      episode_length_buf=torch.ones(4, dtype=torch.long),
      scene=SimpleNamespace(terrain=SimpleNamespace(terrain_types=torch.zeros(4, dtype=torch.long))),
      termination_manager=termination_manager,
    )
    monitor._command = command
    monitor._fall_termination_names = ("base_contact", "bad_orientation", "root_height")
    monitor._illegal_contact_termination_names = ("base_contact",)
    monitor._exclude_recovery = True
    monitor._column_names = ("pyramid_stairs",)
    monitor._totals = {
      "pyramid_stairs": {
        "episodes": 0.0,
        "success": 0.0,
        "progress": 0.0,
        "max_progress": 0.0,
        "stall_steps": 0.0,
        "active_steps": 0.0,
        "success_time": 0.0,
        "fall": 0.0,
        "illegal_contact": 0.0,
      }
    }

    monitor.reset_idx(torch.arange(4))

    total = monitor._totals["pyramid_stairs"]
    self.assertEqual(total["episodes"], 1.0)
    self.assertEqual(total["success"], 1.0)
    self.assertEqual(total["fall"], 1.0)
    self.assertEqual(total["illegal_contact"], 1.0)

  def test_g1_aligned_blind_teacher_shares_student_contract_and_recovery_config(self) -> None:
    teacher_id = "Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-v0"
    student_id = "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-v0"
    teacher_cfg = load_env_cfg(teacher_id)
    student_cfg = load_env_cfg(student_id)
    blind_cfg = load_env_cfg("Instinct-G1-Blind-AMP-Rough-NoShoe")
    self.assertEqual(teacher_cfg.observations["policy"].terms.keys(), student_cfg.observations["policy"].terms.keys())
    self.assertEqual(teacher_cfg.observations["critic"].terms.keys(), student_cfg.observations["critic"].terms.keys())
    self.assertEqual(teacher_cfg.scene.terrain.terrain_type, blind_cfg.scene.terrain.terrain_type)
    self.assertEqual(
      teacher_cfg.scene.terrain.max_init_terrain_level,
      blind_cfg.scene.terrain.max_init_terrain_level,
    )
    self.assertEqual(
      teacher_cfg.scene.terrain.terrain_generator.size,
      blind_cfg.scene.terrain.terrain_generator.size,
    )
    self.assertEqual(
      teacher_cfg.scene.terrain.terrain_generator.num_rows,
      blind_cfg.scene.terrain.terrain_generator.num_rows,
    )
    self.assertEqual(
      teacher_cfg.scene.terrain.terrain_generator.num_cols,
      blind_cfg.scene.terrain.terrain_generator.num_cols,
    )
    self.assertEqual(teacher_cfg.commands, blind_cfg.commands)
    self.assertEqual(teacher_cfg.rewards, blind_cfg.rewards)
    self.assertEqual(teacher_cfg.events, blind_cfg.events)
    self.assertEqual(teacher_cfg.terminations, blind_cfg.terminations)
    self.assertEqual(teacher_cfg.curriculum, blind_cfg.curriculum)
    self.assertEqual(teacher_cfg.actions, blind_cfg.actions)
    self.assertEqual(teacher_cfg.sim, blind_cfg.sim)
    self.assertEqual(teacher_cfg.scene.sensors[:-1], blind_cfg.scene.sensors)
    self.assertEqual(teacher_cfg.scene.sensors[-1].name, "camera")
    self.assertIn("setup_blind_amp_recovery", teacher_cfg.events)
    self.assertIn("reset_from_motion", teacher_cfg.events)
    self.assertEqual(
      teacher_cfg.events["setup_blind_amp_recovery"].params["recovery_env_ratio"],
      0.4,
    )
    terrains = teacher_cfg.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(tuple(terrains), ("flat", "random_rough"))
    self.assertEqual(terrains["flat"].proportion, 0.4)
    self.assertEqual(terrains["random_rough"].proportion, 0.6)
    command = teacher_cfg.commands["base_velocity"]
    self.assertEqual(command.ranges.lin_vel_x, (-1.5, 3.0))
    self.assertEqual(command.ranges.lin_vel_y, (-1.0, 1.0))
    teacher_agent = load_instinct_rl_cfg(teacher_id)
    student_agent = load_instinct_rl_cfg(student_id)
    blind_agent = load_instinct_rl_cfg("Instinct-G1-Blind-AMP-Rough-NoShoe")
    self.assertEqual(teacher_agent.policy.class_name, student_agent.policy.class_name)
    self.assertTrue(teacher_agent.policy.blind_mode)
    self.assertFalse(student_agent.policy.blind_mode)
    self.assertEqual(teacher_agent.algorithm, blind_agent.algorithm)
    self.assertEqual(teacher_agent.normalizers, blind_agent.normalizers)
    self.assertEqual(teacher_agent.num_steps_per_env, blind_agent.num_steps_per_env)
    self.assertEqual(teacher_agent.max_iterations, blind_agent.max_iterations)
    self.assertEqual(teacher_agent.save_interval, blind_agent.save_interval)

  def test_touchdown_stride_progress_scores_only_forward_stair_touchdowns(self) -> None:
    class FakeContactSensor:
      def __init__(self) -> None:
        self.first_contact = torch.zeros(4, 2, dtype=torch.bool)

      def compute_first_contact(self, dt: float) -> torch.Tensor:
        self.asserted_dt = dt
        return self.first_contact

    foot_positions = torch.zeros(4, 6, 3)
    robot = SimpleNamespace(
      data=SimpleNamespace(
        body_link_pos_w=foot_positions,
        root_link_pos_w=torch.zeros(4, 3),
        heading_w=torch.zeros(4),
      ),
    )
    contact = FakeContactSensor()
    command_values = torch.tensor(
      [
        [0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 0.7],
        [0.5, 0.0, 0.0],
      ],
    )
    command_term = SimpleNamespace(
      terrain_name_indices={
        "pyramid_stairs": torch.tensor([True, True, True, False]),
        "pyramid_stairs_inv": torch.tensor([False, False, False, True]),
      },
    )
    command_manager = SimpleNamespace(
      get_term=lambda name: command_term,
      get_command=lambda name: command_values,
    )
    env = SimpleNamespace(
      num_envs=4,
      device="cpu",
      step_dt=0.02,
      scene={"robot": robot, "contact_forces": contact},
      command_manager=command_manager,
    )
    asset_cfg = SimpleNamespace(name="robot", body_ids=(3, 5))
    params = {
      "sensor_name": "contact_forces",
      "command_name": "base_velocity",
      "asset_cfg": asset_cfg,
      "terrain_names": ("pyramid_stairs", "pyramid_stairs_inv"),
      "command_threshold": 0.3,
      "min_stride": 0.20,
      "target_stride": 0.27,
      "plateau_max_stride": 0.38,
      "max_stride": 0.45,
      "min_height_change": 0.03,
      "same_step_penalty": 0.25,
    }
    reward_cfg = SimpleNamespace(params=params)
    reward_term = parkour_mdp.touchdown_stride_progress(reward_cfg, env)

    contact.first_contact[:, 0] = True
    torch.testing.assert_close(reward_term(env, **params), torch.zeros(4))

    foot_positions[:, 5, 0] = torch.tensor([0.20, 0.35, 0.35, 0.35])
    foot_positions[0, 5, 2] = 0.10
    foot_positions[1, 5, 2] = 0.10
    foot_positions[3, 5, 2] = -0.10
    robot.data.root_link_pos_w[:, 0] = 0.15
    contact.first_contact.zero_()
    contact.first_contact[:, 1] = True
    torch.testing.assert_close(
      reward_term(env, **params),
      torch.tensor([0.0, 50.0, 0.0, 50.0]),
    )

    foot_positions[:, 3, 0] = 0.95
    foot_positions[0, 3, 2] = 0.20
    foot_positions[1, 3, 2] = 0.20
    foot_positions[3, 3, 2] = -0.20
    robot.data.root_link_pos_w[:, 0] = 0.30
    contact.first_contact.zero_()
    contact.first_contact[:, 0] = True
    torch.testing.assert_close(
      reward_term(env, **params),
      torch.tensor([-33.333332, -16.666668, 0.0, -16.666668]),
    )

    # The trailing foot can advance by a full 0.35 m tread depth while still
    # landing on the same stair; this must remain a same-step touchdown.
    foot_positions[:, 5, 0] = 1.30
    foot_positions[:, 5, 2] = 0.20
    foot_positions[3, 5, 2] = -0.20
    robot.data.root_link_pos_w[:, 0] = 0.45
    contact.first_contact.zero_()
    contact.first_contact[:, 1] = True
    torch.testing.assert_close(
      reward_term(env, **params),
      torch.tensor([-12.5, -12.5, 0.0, 0.0]),
    )

    reward_term.reset(torch.tensor([0]))
    foot_positions[0, 3, 0] += 0.60
    self.assertEqual(reward_term(env, **params)[0].item(), 0.0)

  def test_downstairs_progress_uses_terrain_height_instead_of_ankle_height(self) -> None:
    class FakeContactSensor:
      def __init__(self) -> None:
        self.first_contact = torch.zeros(1, 2, dtype=torch.bool)

      def compute_first_contact(self, dt: float) -> torch.Tensor:
        return self.first_contact

    foot_positions = torch.zeros(1, 2, 3)
    robot = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=foot_positions, heading_w=torch.zeros(1)))
    contact = FakeContactSensor()
    left_scan = SimpleNamespace(
      data=SimpleNamespace(
        distances=torch.ones(1, 2),
        hit_pos_w=torch.tensor([[[0.0, 0.0, 0.20], [0.0, 0.0, 0.20]]]),
      )
    )
    right_scan = SimpleNamespace(
      data=SimpleNamespace(
        distances=torch.ones(1, 2),
        hit_pos_w=torch.tensor([[[0.0, 0.0, 0.20], [0.0, 0.0, 0.20]]]),
      )
    )
    command_term = SimpleNamespace(
      terrain_name_indices={"pyramid_stairs_inv": torch.tensor([True])},
    )
    env = SimpleNamespace(
      num_envs=1,
      device="cpu",
      step_dt=0.02,
      scene={
        "robot": robot,
        "contact_forces": contact,
        "left_height_scanner": left_scan,
        "right_height_scanner": right_scan,
      },
      command_manager=SimpleNamespace(
        get_term=lambda name: command_term,
        get_command=lambda name: torch.tensor([[0.5, 0.0, 0.0]]),
      ),
    )
    params = {
      "sensor_name": "contact_forces",
      "command_name": "base_velocity",
      "asset_cfg": SimpleNamespace(name="robot", body_ids=(0, 1)),
      "terrain_names": ("pyramid_stairs_inv",),
      "command_threshold": 0.3,
      "min_stride": 0.20,
      "target_stride": 0.27,
      "plateau_max_stride": 0.38,
      "max_stride": 0.45,
      "min_height_change": 0.03,
      "same_step_penalty": 0.0,
      "height_scanner_names": ("left_height_scanner", "right_height_scanner"),
    }
    reward_term = parkour_mdp.touchdown_stride_progress(SimpleNamespace(params=params), env)

    contact.first_contact[0, 0] = True
    torch.testing.assert_close(reward_term(env, **params), torch.zeros(1))

    contact.first_contact[:] = torch.tensor([[False, True]])
    foot_positions[0, 1] = torch.tensor([0.30, 0.0, -0.20])
    torch.testing.assert_close(reward_term(env, **params), torch.zeros(1))

    contact.first_contact[:] = torch.tensor([[True, False]])
    foot_positions[0, 0] = torch.tensor([0.60, 0.0, 0.50])
    left_scan.data.hit_pos_w[..., 2] = 0.10
    torch.testing.assert_close(reward_term(env, **params), torch.tensor([50.0]))

  def test_g1_no_shoe_step_robust_applies_random_deadbands_and_final_standing_mask(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-NoShoe-StepRobust-v0")
    terrain_cfg = cfg.scene.terrain.terrain_generator
    num_cols = terrain_cfg.num_cols

    class FakeScene(dict):
      def __init__(self, robot, terrain):
        super().__init__(robot=robot, terrain=terrain)
        self.terrain = terrain

    robot_data = SimpleNamespace(
      root_link_pos_w=torch.zeros(num_cols, 3),
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(num_cols, 1),
      heading_w=torch.zeros(num_cols),
    )
    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=terrain_cfg),
      terrain_types=torch.arange(num_cols),
      terrain_levels=torch.zeros(num_cols, dtype=torch.long),
      flat_patches={"target": torch.zeros(1, num_cols, 1, 3)},
    )
    env = SimpleNamespace(
      num_envs=num_cols,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(SimpleNamespace(data=robot_data), terrain),
    )
    command = PoseVelocityCommand(cfg.commands["base_velocity"], env)
    env_ids = torch.arange(num_cols)
    command.cfg.rel_standing_envs = 0.0
    torch.manual_seed(13)
    command._resample_command(env_ids)
    command._update_command()

    rough_ids = command.terrain_name_indices["perlin_rough"]
    stand_ids = command.terrain_name_indices["perlin_rough_stand"]
    self.assertTrue(torch.all(command.random_velocity_indices[rough_ids]))
    self.assertTrue(torch.all(command.random_velocity_indices[stand_ids]))
    self.assertFalse(torch.any(command.turning_velocity_indices))

    rough_commands = command.command[rough_ids]
    rough_linear_speed = torch.linalg.vector_norm(rough_commands[:, :2], dim=-1)
    self.assertTrue(torch.all((rough_linear_speed == 0.0) | (rough_linear_speed > 0.15)))
    self.assertTrue(torch.all((rough_commands[:, 2] == 0.0) | (torch.abs(rough_commands[:, 2]) > 0.5)))

    stand_commands = command.command[stand_ids]
    torch.testing.assert_close(stand_commands[:, :2], torch.zeros_like(stand_commands[:, :2]))
    self.assertTrue(torch.all((stand_commands[:, 2] == 0.0) | (torch.abs(stand_commands[:, 2]) > 0.5)))

    standing_id = torch.where(rough_ids)[0][0]
    command.is_standing_env[standing_id] = True
    command._update_command()
    torch.testing.assert_close(command.command[standing_id], torch.zeros(3))

  def test_g1_parkour_uses_instinctlab_reward_set_with_parkour_safety_additions(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")

    self.assertEqual(
      tuple(cfg.rewards.keys()),
      (
        "track_lin_vel_xy_exp",
        "track_ang_vel_z_exp",
        "heading_error",
        "dont_wait",
        "is_alive",
        "stand_still",
        "volume_points_penetration",
        "feet_air_time",
        "feet_slide",
        "foot_stumble",
        "joint_deviation_hip",
        "ang_vel_xy_l2",
        "dof_torques_l2",
        "dof_acc_l2",
        "dof_vel_l2",
        "action_rate_l2",
        "flat_orientation_l2",
        "pelvis_orientation_l2",
        "feet_flat_ori",
        "feet_at_plane",
        "feet_near_edge",
        "swing_over_clearance",
        "swing_min_clearance",
        "feet_close_xy",
        "energy",
        "freeze_upper_body",
        "dof_pos_limits",
        "torque_limits",
        "undesired_contacts",
      ),
    )
    self.assertEqual(cfg.rewards["dont_wait"].weight, -1.0)
    self.assertEqual(cfg.rewards["feet_air_time"].weight, 0.5)
    self.assertEqual(cfg.rewards["feet_slide"].weight, -0.4)
    self.assertEqual(cfg.rewards["feet_flat_ori"].weight, -0.8)
    self.assertEqual(cfg.rewards["feet_at_plane"].weight, -0.35)
    self.assertEqual(cfg.rewards["feet_near_edge"].weight, -0.2)
    self.assertEqual(cfg.rewards["swing_over_clearance"].weight, 0.0)
    self.assertEqual(cfg.rewards["swing_min_clearance"].weight, -0.15)
    self.assertEqual(cfg.rewards["swing_min_clearance"].params["min_clearance"], 0.06)
    self.assertEqual(cfg.rewards["feet_close_xy"].weight, 0.4)
    self.assertEqual(cfg.rewards["feet_close_xy"].params["threshold"], 0.12)
    self.assertNotIn("signed_distance", cfg.rewards["feet_close_xy"].params)
    self.assertEqual(cfg.rewards["foot_stumble"].weight, 0.0)
    self.assertEqual(cfg.rewards["feet_at_plane"].params["height_offset"], 0.058)
    self.assertEqual(cfg.rewards["swing_over_clearance"].params["height_offset"], 0.058)
    self.assertEqual(cfg.rewards["swing_min_clearance"].params["height_offset"], 0.058)

  def test_feet_close_signed_distance_keeps_penalizing_crossed_feet(self) -> None:
    foot_positions = torch.tensor(
      [
        [[0.0, 0.08, 0.0], [0.0, -0.08, 0.0]],
        [[0.0, 0.04, 0.0], [0.0, -0.04, 0.0]],
        [[0.0, -0.08, 0.0], [0.0, 0.08, 0.0]],
      ],
    )
    robot = SimpleNamespace(
      data=SimpleNamespace(
        body_link_pos_w=foot_positions,
        heading_w=torch.zeros(3),
      ),
    )
    env = SimpleNamespace(scene={"robot": robot})
    asset_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])

    signed_reward = parkour_mdp.feet_close_xy_gauss(
      env,
      threshold=0.14,
      asset_cfg=asset_cfg,
      std=math.sqrt(0.05),
      signed_distance=True,
    )
    legacy_reward = parkour_mdp.feet_close_xy_gauss(
      env,
      threshold=0.12,
      asset_cfg=asset_cfg,
      std=math.sqrt(0.05),
    )

    self.assertEqual(signed_reward[0].item(), 0.0)
    self.assertLess(signed_reward[1].item(), 0.0)
    self.assertLess(signed_reward[2].item(), signed_reward[1].item())
    self.assertEqual(legacy_reward[2].item(), 0.0)

  def test_g1_parkour_randomizes_camera_offsets_for_training_only(self) -> None:
    train_cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")
    play_cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-Play-v0")

    event = train_cfg.events["random_camera_offsets"]

    self.assertIs(event.func, parkour_mdp.randomize_camera_offsets)
    self.assertEqual(event.mode, "reset")
    self.assertEqual(event.params["asset_cfg"].name, "camera")
    self.assertEqual(event.params["offset_pose_ranges"]["x"], (-0.005, 0.005))
    self.assertEqual(event.params["offset_pose_ranges"]["y"], (-0.005, 0.005))
    self.assertEqual(event.params["offset_pose_ranges"]["z"], (-0.01, 0.01))
    self.assertEqual(
      event.params["offset_pose_ranges"]["pitch"],
      (-math.radians(5.0), math.radians(5.0)),
    )
    self.assertIsNone(play_cfg.events["random_camera_offsets"])

  def test_g1_parkour_uses_full_depth_noise_recipe(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Target-Amp-G1-v0")
    camera = next(sensor for sensor in cfg.scene.sensors if sensor.name == "camera")

    self.assertEqual(
      tuple(camera.noise_pipeline.keys()),
      (
        "crop_and_resize",
        "stereo",
        "sky_artifact",
        "gaussian_blur",
        "depth_normalization",
        "ood",
      ),
    )
    self.assertIsInstance(camera.noise_pipeline["stereo"], DepthSteroNoiseCfg)
    self.assertIsInstance(camera.noise_pipeline["sky_artifact"], DepthSkyArtifactNoiseCfg)
    self.assertIsInstance(camera.noise_pipeline["ood"], DepthOodNoiseCfg)
    self.assertEqual(camera.noise_pipeline["depth_normalization"].depth_range, (0.0, 2.5))
    self.assertEqual(camera.noise_pipeline["ood"].probability, 0.004)

  def test_g1_parkour_base_training_schedule_is_longer(self) -> None:
    cfg = load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-v0")

    self.assertEqual(cfg.max_iterations, 80000)
    self.assertEqual(cfg.save_interval, 2000)

  def test_g1_terrain_scan_play_uses_clean_scan_without_curriculum(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Terrain-Scan-G1-Play-v0")

    self.assertEqual(cfg.curriculum, {})
    self.assertIs(cfg.observations["policy"].terms["height_scan"].func, parkour_mdp.height_scan)
    self.assertEqual(cfg.scene.num_envs, 10)

  def test_g1_terrain_scan_clean_ablation_uses_clean_policy_scan(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Terrain-Scan-G1-v0")

    set_g1_terrain_scan_clean_scan(cfg)

    self.assertIs(cfg.observations["policy"].terms["height_scan"].func, parkour_mdp.height_scan)
    self.assertEqual(cfg.observations["policy"].terms["height_scan"].params, {"sensor_name": "terrain_scan"})
    self.assertNotIn("scan_noise_alpha", cfg.curriculum)
    self.assertIn("terrain_levels", cfg.curriculum)

  def test_train_clean_terrain_scan_flag_updates_cfg_and_run_name(self) -> None:
    train_cfg = replace(
      TrainConfig.from_task("Instinct-Parkour-Terrain-Scan-G1-v0"),
      clean_terrain_scan=True,
    )

    _apply_clean_terrain_scan_ablation("Instinct-Parkour-Terrain-Scan-G1-v0", train_cfg)

    self.assertIs(train_cfg.env.observations["policy"].terms["height_scan"].func, parkour_mdp.height_scan)
    self.assertNotIn("scan_noise_alpha", train_cfg.env.curriculum)
    self.assertEqual(train_cfg.agent.run_name, "clean_scan")

  def test_scan_noise_curriculum_maps_terrain_level_to_alpha(self) -> None:
    class FakeScanTerm:
      def __init__(self) -> None:
        self.alpha = None

      def set_noise_alpha(self, alpha):
        self.alpha = alpha

    scan_term = FakeScanTerm()
    env = SimpleNamespace(
      scene=SimpleNamespace(
        terrain=SimpleNamespace(terrain_levels=torch.tensor([2.0, 4.0, 6.0])),
      ),
      observation_manager=SimpleNamespace(
        get_term_cfg=lambda _group, _term: SimpleNamespace(func=scan_term),
      ),
    )

    state = parkour_mdp.terrain_scan_noise_alpha(env, [0, 1, 2], start_level=2, end_level=6)

    self.assertAlmostEqual(float(scan_term.alpha), 0.5)
    self.assertAlmostEqual(float(state["alpha"]), 0.5)
    self.assertAlmostEqual(float(state["terrain_level_mean"]), 4.0)

  def test_training_uses_world_camera_while_play_tracks_robot(self) -> None:
    train = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1")
    play = load_env_cfg(
      "Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1",
      play=True,
    )

    self.assertEqual(train.viewer.origin_type, ViewerConfig.OriginType.WORLD)
    self.assertEqual(train.viewer.lookat, (0.0, 0.0, 0.0))
    self.assertEqual(train.viewer.distance, 15.0)
    self.assertEqual(play.viewer.origin_type, ViewerConfig.OriginType.ASSET_BODY)
    self.assertEqual(play.scene.num_envs, 32)

  def test_quadruped_depth_tasks_exclude_discrete_box_terrains(self) -> None:
    task_ids = (
      "Instinct-Parkour-Depth-Belief-Go2-v0",
      "Instinct-Parkour-Depth-Belief-A2-v0",
      "Instinct-Parkour-Route-Teacher-Go2-v1",
      "Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1",
    )

    for task_id in task_ids:
      with self.subTest(task_id=task_id):
        cfg = load_env_cfg(task_id)
        terrain_names = cfg.scene.terrain.terrain_generator.sub_terrains
        self.assertNotIn("boxes", terrain_names)
        self.assertNotIn("dense_boxes", terrain_names)
        self.assertEqual(len(terrain_names), 8)
        self.assertEqual(cfg.scene.terrain.terrain_generator.num_cols, 20)

    terrain_cfg = load_env_cfg(
      "Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1"
    ).scene.terrain.terrain_generator
    terrain_generator = terrain_cfg.class_type(terrain_cfg, device="cpu")
    self.assertEqual(terrain_generator.terrain_origins.shape, (10, 20, 3))
    self.assertEqual(terrain_generator.flat_patches["target"].shape[:2], (10, 20))

  def test_go2_and_a2_use_reference_forward_ranges(self) -> None:
    go2 = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1")
    a2 = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-A2-v1")

    self.assertEqual(
      go2.commands["base_velocity"].velocity_ranges["square_gaps"]["lin_vel_x"],
      (0.5, 0.9),
    )
    self.assertEqual(
      go2.commands["base_velocity"].velocity_ranges["pyramid_stairs"]["lin_vel_x"],
      (0.4, 0.9),
    )
    self.assertEqual(
      a2.commands["base_velocity"].velocity_ranges["square_gaps"]["lin_vel_x"],
      (0.4, 0.8),
    )
    self.assertEqual(
      a2.commands["base_velocity"].velocity_ranges["pyramid_stairs"]["lin_vel_x"],
      (0.3, 0.8),
    )
    self.assertTrue(go2.commands["base_velocity"].only_positive_lin_vel_x)
    self.assertTrue(a2.commands["base_velocity"].only_positive_lin_vel_x)

  def test_go2_camera_uses_low_pitch_debug_position(self) -> None:
    go2 = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1")
    camera = next(sensor for sensor in go2.scene.sensors if sensor.name == "camera")
    pitch = math.radians(10.0)

    self.assertEqual(camera.offset.pos, (0.25, 0.0, 0.10))
    self.assertAlmostEqual(camera.offset.rot[0], math.cos(pitch / 2.0))
    self.assertAlmostEqual(camera.offset.rot[2], math.sin(pitch / 2.0))

  def test_route_teacher_height_scan_is_shifted_forward(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Route-Teacher-Go2-v1")
    terrain_scan = next(sensor for sensor in cfg.scene.sensors if sensor.name == "terrain_scan")

    self.assertEqual(terrain_scan.frame.name, "base_link")
    self.assertEqual(terrain_scan.pattern.size, (1.6, 1.0))
    self.assertEqual(terrain_scan.pattern.resolution, 0.1)
    self.assertEqual(terrain_scan.pattern.x_offset, 0.40)

  def test_route_randomization_trains_yaw_tracking(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1")
    terrains = cfg.scene.terrain.terrain_generator.sub_terrains

    self.assertEqual(
      terrains["square_gaps"].flat_patch_sampling["target"].y_range,
      (-0.3, 0.3),
    )
    self.assertEqual(terrains["square_gaps"].gap_distance_range, (0.05, 0.55))
    self.assertEqual(
      terrains["pyramid_stairs"].flat_patch_sampling["target"].y_range,
      (-0.5, 0.5),
    )
    self.assertEqual(
      terrains["pyramid_stairs"].flat_patch_sampling["target"].x_range,
      (3.55, 3.75),
    )
    self.assertEqual(terrains["pyramid_stairs"].step_width, 0.50)
    self.assertEqual(terrains["pyramid_stairs_inv"].step_width, 0.50)
    self.assertEqual(
      terrains["pyramid_stairs_high"].flat_patch_sampling["target"].y_range,
      (-1.0, 1.0),
    )
    self.assertEqual(
      terrains["perlin_rough_stand"].flat_patch_sampling["target"].y_range,
      (-0.25, 0.25),
    )
    self.assertEqual(cfg.events["reset_base"].params["pose_range"]["x"], (-0.2, 0.2))
    self.assertEqual(cfg.events["reset_base"].params["pose_range"]["y"], (-0.2, 0.2))
    self.assertEqual(cfg.events["reset_base"].params["pose_range"]["yaw"], (-0.6, 0.6))

  def test_route_reward_weights_discourage_sprint_to_goal(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Route-Teacher-Go2-v1")

    self.assertEqual(cfg.rewards["track_linear_velocity"].weight, 3.0)
    self.assertEqual(cfg.rewards["track_angular_velocity"].weight, 1.0)
    self.assertEqual(cfg.rewards["goal_progress"].weight, 2.0)
    self.assertEqual(cfg.rewards["goal_success"].weight, 8.0)
    self.assertEqual(cfg.rewards["action_rate_l2"].weight, -0.2)
    self.assertEqual(cfg.rewards["route_overspeed"].weight, -2.0)
    self.assertEqual(cfg.rewards["foot_stumble"].weight, -1.0)
    self.assertEqual(cfg.rewards["foot_edge"].weight, -0.2)
    self.assertEqual(
      cfg.rewards["foot_edge"].params["height_sensor_name"],
      "foot_height_scan",
    )
    feet_contact = next(sensor for sensor in cfg.scene.sensors if sensor.name == "feet_ground_contact")
    self.assertEqual(feet_contact.history_length, 3)

  def test_route_command_uses_mjlab_terrain_type_indices(self) -> None:
    cfg = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1")
    terrain_cfg = cfg.scene.terrain.terrain_generator
    num_cols = terrain_cfg.num_cols

    class FakeScene(dict):
      def __init__(self, robot, terrain):
        super().__init__(robot=robot, terrain=terrain)
        self.terrain = terrain

    terrain = SimpleNamespace(
      cfg=SimpleNamespace(terrain_generator=terrain_cfg),
      terrain_types=torch.arange(num_cols),
      flat_patches={
        "target": torch.zeros(1, num_cols, 1, 3),
      },
    )
    env = SimpleNamespace(
      num_envs=num_cols,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(SimpleNamespace(), terrain),
    )
    command = PoseVelocityCommand(cfg.commands["base_velocity"], env)

    moving = ~command.random_velocity_indices
    moving_ranges = {
      tuple(round(float(value), 3) for value in row.tolist())
      for row in command.lin_vel_x_range[moving].unique(dim=0)
    }
    self.assertIn((0.4, 0.9), moving_ranges)
    self.assertIn((0.5, 0.9), moving_ranges)
    torch.testing.assert_close(
      command.lin_vel_x_range[~moving],
      torch.tensor([[0.0, 0.0]]).repeat(int((~moving).sum()), 1),
    )
    self.assertEqual(int((~moving).sum()), 1)

  def test_depth_policy_is_deployable_and_teacher_matches_critic(self) -> None:
    student = load_env_cfg("Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1")
    teacher = load_env_cfg("Instinct-Parkour-Route-Teacher-Go2-v1")

    self.assertNotIn("base_lin_vel", student.observations["policy"].terms)
    self.assertIn("depth_packet", student.observations["policy"].terms)
    self.assertEqual(
      list(teacher.observations["policy"].terms),
      list(student.observations["critic"].terms),
    )
    self.assertNotIn("camera", [sensor.name for sensor in teacher.scene.sensors])

  def test_route_tasks_select_expected_algorithms(self) -> None:
    one_stage = load_instinct_rl_cfg(
      "Instinct-Parkour-Route-Depth-Belief-OneStage-Go2-v1"
    )
    teacher = load_instinct_rl_cfg("Instinct-Parkour-Route-Teacher-Go2-v1")
    student = load_instinct_rl_cfg("Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1")

    self.assertEqual(one_stage.algorithm.class_name, "PPO")
    self.assertEqual(teacher.algorithm.class_name, "PPO")
    self.assertEqual(student.algorithm.class_name, "TPPO")
    self.assertFalse(student.algorithm.using_ppo)
    self.assertIs(
      load_runner_cls("Instinct-Parkour-Route-Depth-Belief-Student-Go2-v1"),
      PrivilegedTeacherStudentRunner,
    )

  def test_curriculum_uses_success_and_keeps_standing_terrain_neutral(self) -> None:
    class FakeTerrain:
      def __init__(self):
        self.terrain_levels = torch.tensor([1, 1, 1])
        self.updated = None

      def update_env_origins(self, env_ids, move_up, move_down):
        self.updated = (env_ids.clone(), move_up.clone(), move_down.clone())

    command = SimpleNamespace(
      goal_success=torch.tensor([True, False, False]),
      is_standing_env=torch.tensor([False, False, False]),
      random_velocity_indices=torch.tensor([False, False, True]),
    )
    terrain = FakeTerrain()
    env = SimpleNamespace(
      device="cpu",
      episode_length_buf=torch.tensor([10, 10, 10]),
      scene=SimpleNamespace(terrain=terrain),
      command_manager=SimpleNamespace(get_term=lambda _name: command),
    )

    parkour_mdp.terrain_levels_route_success(env, [0, 1, 2], "base_velocity")

    _, move_up, move_down = terrain.updated
    torch.testing.assert_close(move_up, torch.tensor([True, False, False]))
    torch.testing.assert_close(move_down, torch.tensor([False, True, False]))

  def test_goal_rewards_read_route_state(self) -> None:
    command = SimpleNamespace(
      step_progress=torch.tensor([0.01, -0.04]),
      just_succeeded=torch.tensor([True, False]),
      stalled=torch.tensor([False, True]),
    )
    env = SimpleNamespace(
      step_dt=0.02,
      command_manager=SimpleNamespace(get_term=lambda _name: command),
    )

    torch.testing.assert_close(
      parkour_mdp.goal_progress(env, "base_velocity"),
      torch.tensor([0.5, -1.0]),
    )
    torch.testing.assert_close(
      parkour_mdp.goal_success(env, "base_velocity"),
      torch.tensor([50.0, 0.0]),
    )
    torch.testing.assert_close(
      parkour_mdp.goal_stall(env, "base_velocity"),
      torch.tensor([0.0, 1.0]),
    )

  def test_route_overspeed_penalizes_forward_speed_above_command_margin(self) -> None:
    command = torch.tensor(
      [
        [0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
      ]
    )
    robot = SimpleNamespace(
      data=SimpleNamespace(
        root_link_lin_vel_b=torch.tensor(
          [
            [0.6, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
          ]
        )
      )
    )
    env = SimpleNamespace(
      scene={"robot": robot},
      command_manager=SimpleNamespace(get_command=lambda _name: command),
    )

    torch.testing.assert_close(
      parkour_mdp.route_overspeed(env, "base_velocity", margin=0.2),
      torch.tensor([0.0, 0.3, 0.1]),
    )

  def test_foot_stumble_penalizes_side_impacts(self) -> None:
    force_history = torch.tensor(
      [
        [
          [[9.0, 0.0, 2.0]],
          [[1.0, 0.0, 2.0]],
          [[10.0, 0.0, 0.0]],
          [[0.0, 0.0, 5.0]],
        ],
        [
          [[3.0, 0.0, 2.0]],
          [[0.0, 0.0, 2.0]],
          [[0.0, 0.0, 0.0]],
          [[1.0, 1.0, 1.0]],
        ],
      ]
    )
    env = SimpleNamespace(
      scene={
        "feet_ground_contact": SimpleNamespace(
          data=SimpleNamespace(force_history=force_history)
        )
      }
    )

    torch.testing.assert_close(
      parkour_mdp.foot_stumble(env, "feet_ground_contact"),
      torch.tensor([2.0, 0.0]),
    )

  def test_foot_stumble_falls_back_to_current_contact_force(self) -> None:
    contact_force = torch.tensor(
      [
        [
          [9.0, 0.0, 2.0],
          [1.0, 0.0, 2.0],
        ],
        [
          [3.0, 0.0, 2.0],
          [0.0, 0.0, 2.0],
        ],
      ]
    )
    env = SimpleNamespace(
      scene={
        "feet_ground_contact": SimpleNamespace(
          data=SimpleNamespace(force_history=None, force=contact_force)
        )
      },
      num_envs=2,
      device="cpu",
    )

    torch.testing.assert_close(
      parkour_mdp.foot_stumble(env, "feet_ground_contact"),
      torch.tensor([1.0, 0.0]),
    )

  def test_foot_stumble_compares_same_instant_and_counts_each_foot_once(self) -> None:
    history = torch.tensor([
      [
        [[20., 0., 0.], [0., 0., 100.], [20., 0., 0.]],
        [[20., 0., 10.], [0., 0., 100.], [0., 0., 0.]],
      ],
      [
        [[30., 0., 2.], [0., 0., 100.], [40., 0., 2.]],
        [[0., 0., 100.], [0., 0., 0.], [0., 0., 0.]],
      ],
    ])
    env = SimpleNamespace(scene={
      "feet": SimpleNamespace(data=SimpleNamespace(force_history=history)),
    })
    torch.testing.assert_close(
      parkour_mdp.foot_stumble(env, "feet", horizontal_to_vertical_ratio=2.5),
      torch.tensor([1., 1.]),
    )

  def test_foot_edge_penalizes_contact_near_height_discontinuity(self) -> None:
    hit_z = torch.tensor(
      [
        [
          [0.0, 0.0, 0.2, 0.2],
          [0.0, 0.0, 0.0, 0.0],
        ],
        [
          [0.0, 0.0, 0.2, 0.2],
          [0.0, 0.0, 0.2, 0.2],
        ],
      ]
    )
    hit_pos_w = torch.zeros(2, 8, 3)
    hit_pos_w[:, :, 2] = hit_z.reshape(2, 8)
    height_scan = SimpleNamespace(
      data=SimpleNamespace(
        distances=torch.ones(2, 8),
        hit_pos_w=hit_pos_w,
        normals_w=torch.tensor([[[0.0, 0.0, 1.0]] * 8] * 2),
      )
    )
    contact = SimpleNamespace(
      data=SimpleNamespace(
        found=torch.tensor(
          [
            [True, True],
            [False, True],
          ]
        )
      )
    )
    env = SimpleNamespace(
      num_envs=2,
      device="cpu",
      scene={
        "feet_ground_contact": contact,
        "foot_height_scan": height_scan,
      },
    )

    torch.testing.assert_close(
      parkour_mdp.foot_edge(
        env,
        contact_sensor_name="feet_ground_contact",
        height_sensor_name="foot_height_scan",
        height_diff_threshold=0.05,
        max_height_diff=0.25,
      ),
      torch.tensor([0.75, 0.75]),
    )

  def test_swing_min_clearance_penalizes_low_swing_over_local_step(self) -> None:
    robot = SimpleNamespace(
      data=SimpleNamespace(
        body_link_pos_w=torch.tensor(
          [
            [[0.0, 0.0, 0.20], [0.0, 0.0, 0.10]],
            [[0.0, 0.0, 0.20], [0.0, 0.0, 0.10]],
            [[0.0, 0.0, 0.20], [0.0, 0.0, 0.10]],
          ]
        )
      )
    )
    force_history = torch.zeros(3, 2, 1, 3)
    force_history[2, 0, 0, 2] = 5.0
    contact = SimpleNamespace(data=SimpleNamespace(force_history=force_history))
    left_scan = SimpleNamespace(
      data=SimpleNamespace(
        hit_pos_w=torch.tensor(
          [
            [[0.0, 0.0, 0.00], [0.0, 0.0, 0.15]],
            [[0.0, 0.0, 0.10], [0.0, 0.0, 0.11]],
            [[0.0, 0.0, 0.00], [0.0, 0.0, 0.15]],
          ]
        ),
        distances=torch.ones(3, 2),
      )
    )
    right_scan = SimpleNamespace(
      data=SimpleNamespace(
        hit_pos_w=torch.zeros(3, 2, 3),
        distances=torch.ones(3, 2),
      )
    )
    env = SimpleNamespace(
      num_envs=3,
      device="cpu",
      scene={
        "contact_forces": contact,
        "left_height_scanner": left_scan,
        "right_height_scanner": right_scan,
        "robot": robot,
      },
      command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([[0.5, 0.0, 0.0]] * 3)),
    )

    torch.testing.assert_close(
      parkour_mdp.swing_min_clearance(
        env,
        contact_sensor_name="contact_forces",
        left_height_scanner_name="left_height_scanner",
        right_height_scanner_name="right_height_scanner",
        asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1)),
        height_offset=0.04,
        min_clearance=0.08,
        obstacle_height_threshold=0.03,
        command_name="base_velocity",
      ),
      torch.tensor([0.07, 0.0, 0.0]),
    )

  def test_feet_near_edge_penalizes_sole_points_close_to_edge(self) -> None:
    class Scene(dict):
      pass

    class EdgeObstacle:
      def get_points_near_edge_offset(self, points: torch.Tensor, radius: float) -> torch.Tensor:
        assert points.is_contiguous()
        distance = torch.abs(points[:, 0] - 1.0)
        depth = torch.clamp(radius - distance, min=0.0)
        offset = torch.zeros_like(points)
        offset[:, 0] = depth
        return offset

    robot = SimpleNamespace(
      data=SimpleNamespace(
        body_link_pos_w=torch.tensor(
          [
            [[0.96, 0.0, 0.0], [0.70, 0.0, 0.0]],
            [[0.96, 0.0, 0.0], [0.94, 0.0, 0.0]],
          ]
        ),
        body_link_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 2] * 2),
      )
    )
    contact = SimpleNamespace(
      data=SimpleNamespace(
        found=torch.tensor(
          [
            [True, True],
            [False, True],
          ]
        )
      )
    )
    scene = Scene(
      {
        "feet_ground_contact": contact,
        "robot": robot,
      }
    )
    scene.terrain = SimpleNamespace(virtual_obstacles={"edges": EdgeObstacle()})
    env = SimpleNamespace(
      num_envs=2,
      device="cpu",
      scene=scene,
      common_step_counter=5,
      command_manager=SimpleNamespace(
        get_term=lambda name: SimpleNamespace(
          terrain_name_indices={
            "pyramid_stairs": torch.tensor([True, False]),
            "pyramid_stairs_inv": torch.tensor([False, True]),
          },
        ),
      ),
    )

    torch.testing.assert_close(
      parkour_mdp.feet_near_edge(
        env,
        contact_sensor_name="feet_ground_contact",
        asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1)),
        edge_distance_threshold=0.1,
        foot_points_local=((0.0, 0.0, 0.0),),
      ),
      torch.tensor([0.6, 0.4]),
    )
    torch.testing.assert_close(
      parkour_mdp.feet_near_edge(
        env,
        contact_sensor_name="feet_ground_contact",
        asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1)),
        edge_distance_threshold=0.1,
        foot_points_local=((0.0, 0.0, 0.0),),
        curriculum_start_step=0,
        curriculum_end_step=10,
      ),
      torch.tensor([0.3, 0.2]),
    )
    torch.testing.assert_close(
      parkour_mdp.feet_near_edge(
        env,
        contact_sensor_name="feet_ground_contact",
        asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1)),
        edge_distance_threshold=0.1,
        foot_points_local=((0.0, 0.0, 0.0),),
        curriculum_start_step=0,
        curriculum_end_step=10,
        curriculum_command_name="base_velocity",
        curriculum_terrain_names=("pyramid_stairs",),
        terrain_weight_scales={"pyramid_stairs_inv": 2.0},
      ),
      torch.tensor([0.3, 0.8]),
    )

  def test_volume_penetration_curriculum_scales_only_selected_terrain(self) -> None:
    sensor = SimpleNamespace(
      data=SimpleNamespace(
        penetration_offset=torch.tensor(
          [[[[0.1, 0.0, 0.0]]], [[[0.1, 0.0, 0.0]]], [[[0.1, 0.0, 0.0]]]],
        ),
        points_vel_w=torch.tensor(
          [[[[1.0, 0.0, 0.0]]], [[[1.0, 0.0, 0.0]]], [[[1.0, 0.0, 0.0]]]],
        ),
      ),
    )
    command_term = SimpleNamespace(
      terrain_name_indices={
        "pyramid_stairs": torch.tensor([True, False, False]),
        "pyramid_stairs_inv": torch.tensor([False, True, False]),
      },
    )
    env = SimpleNamespace(
      num_envs=3,
      device="cpu",
      common_step_counter=5,
      scene=SimpleNamespace(sensors={"leg_volume_points": sensor}),
      command_manager=SimpleNamespace(get_term=lambda name: command_term),
    )

    torch.testing.assert_close(
      parkour_mdp.volume_points_penetration(
        env,
        sensor_name="leg_volume_points",
        curriculum_start_step=0,
        curriculum_end_step=10,
        curriculum_command_name="base_velocity",
        curriculum_terrain_names=("pyramid_stairs",),
        terrain_weight_scales={"pyramid_stairs_inv": 2.0},
      ),
      torch.tensor([0.05000005, 0.20000020, 0.10000010]),
    )

  def test_feet_near_edge_uses_per_sole_point_margins(self) -> None:
    class Scene(dict):
      pass

    class EdgeObstacle:
      def get_points_near_edge_offset(self, points: torch.Tensor, radius: float) -> torch.Tensor:
        assert points.is_contiguous()
        distance = torch.abs(points[:, 0] - 1.0)
        depth = torch.clamp(radius - distance, min=0.0)
        offset = torch.zeros_like(points)
        offset[:, 0] = depth
        return offset

    robot = SimpleNamespace(
      data=SimpleNamespace(
        body_link_pos_w=torch.tensor([[[0.9, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        body_link_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 2]),
      )
    )
    contact = SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[True, False]])))
    scene = Scene({"feet_ground_contact": contact, "robot": robot})
    scene.terrain = SimpleNamespace(virtual_obstacles={"edges": EdgeObstacle()})
    env = SimpleNamespace(num_envs=1, device="cpu", scene=scene)

    torch.testing.assert_close(
      parkour_mdp.feet_near_edge(
        env,
        contact_sensor_name="feet_ground_contact",
        asset_cfg=SimpleNamespace(name="robot", body_ids=(0, 1)),
        foot_points_local=((-0.05, 0.0, 0.0), (0.0, 0.0, 0.0), (0.05, 0.0, 0.0)),
        foot_point_edge_margins=(0.03, 0.12, 0.03),
      ),
      torch.tensor([0.16666667]),
    )

  def test_play_debug_helpers_enable_camera_and_resolve_depth_packet(self) -> None:
    camera_cfg = SimpleNamespace(name="camera", debug_vis=False)
    other_cfg = SimpleNamespace(name="terrain_scan", debug_vis=False)
    env_cfg = SimpleNamespace(scene=SimpleNamespace(sensors=(camera_cfg, other_cfg)))

    _enable_camera_debug_visualization(env_cfg)

    self.assertTrue(camera_cfg.debug_vis)
    self.assertFalse(other_cfg.debug_vis)
    packet_slice, packet_shape = _resolve_observation_component_slice(
      {
        "base_ang_vel": (3,),
        "depth_packet": (48 * 64 + 18,),
      },
      "depth_packet",
    )
    self.assertEqual(packet_slice, slice(3, 3 + 48 * 64 + 18))
    self.assertEqual(packet_shape, (48 * 64 + 18,))

  def test_play_debug_helper_enables_selected_terrain_scan_points(self) -> None:
    terrain_scan_cfg = SimpleNamespace(
      name="terrain_scan",
      debug_vis=False,
      viz=SimpleNamespace(
        show_rays=False,
        hit_sphere_radius=0.5,
        hit_sphere_color=(0.0, 1.0, 1.0, 1.0),
        hit_color=(0.0, 1.0, 0.0, 0.8),
      ),
    )
    foot_scan_cfg = SimpleNamespace(
      name="foot_height_scan",
      debug_vis=False,
      viz=SimpleNamespace(show_rays=False, hit_sphere_radius=0.5),
    )
    env_cfg = SimpleNamespace(scene=SimpleNamespace(sensors=(terrain_scan_cfg, foot_scan_cfg)))

    _enable_terrain_scan_debug_visualization(env_cfg, show_rays=True)

    self.assertTrue(terrain_scan_cfg.debug_vis)
    self.assertTrue(terrain_scan_cfg.viz.show_rays)
    self.assertEqual(terrain_scan_cfg.viz.hit_sphere_radius, 0.45)
    self.assertEqual(terrain_scan_cfg.viz.hit_sphere_color, (1.0, 0.0, 1.0, 1.0))
    self.assertEqual(terrain_scan_cfg.viz.hit_color, (1.0, 0.0, 1.0, 0.9))
    self.assertFalse(foot_scan_cfg.debug_vis)

  def test_play_debug_helper_enables_foot_scan_points(self) -> None:
    left_scan_cfg = SimpleNamespace(
      name="left_height_scanner",
      debug_vis=False,
      viz=SimpleNamespace(
        show_rays=False,
        hit_sphere_radius=0.5,
        hit_sphere_color=(1.0, 1.0, 1.0, 1.0),
        hit_color=(1.0, 1.0, 1.0, 1.0),
      ),
    )
    right_scan_cfg = SimpleNamespace(name="right_height_scanner", debug_vis=False, viz=SimpleNamespace(show_rays=False))
    volume_cfg = SimpleNamespace(name="leg_volume_points", debug_vis=False)
    terrain_scan_cfg = SimpleNamespace(name="terrain_scan", debug_vis=False)
    env_cfg = SimpleNamespace(scene=SimpleNamespace(sensors=(left_scan_cfg, right_scan_cfg, volume_cfg, terrain_scan_cfg)))

    _enable_foot_scan_debug_visualization(env_cfg, show_rays=True)

    self.assertTrue(left_scan_cfg.debug_vis)
    self.assertTrue(right_scan_cfg.debug_vis)
    self.assertTrue(volume_cfg.debug_vis)
    self.assertFalse(terrain_scan_cfg.debug_vis)
    self.assertTrue(left_scan_cfg.viz.show_rays)
    self.assertEqual(left_scan_cfg.viz.hit_sphere_radius, 0.08)
    self.assertEqual(left_scan_cfg.viz.hit_sphere_color, (0.0, 1.0, 0.2, 1.0))
    self.assertEqual(left_scan_cfg.viz.hit_color, (0.0, 1.0, 0.2, 0.95))

  def test_play_debug_helper_enables_virtual_edge_visualization(self) -> None:
    calls = []

    class Terrain:
      def set_debug_vis(self, enabled: bool) -> bool:
        calls.append(enabled)
        return True

    env = SimpleNamespace(scene=SimpleNamespace(terrain=Terrain()))

    _enable_virtual_edge_debug_visualization(env)

    self.assertEqual(calls, [True])

  def test_native_terrain_scan_debug_enables_all_envs(self) -> None:
    viewer = SimpleNamespace(_show_all_envs=False)

    self.assertTrue(_enable_native_show_all_envs_for_terrain_scan(viewer, enabled=True, num_envs=4))
    self.assertTrue(viewer._show_all_envs)

    viewer._show_all_envs = False
    self.assertFalse(_enable_native_show_all_envs_for_terrain_scan(viewer, enabled=True, num_envs=1))
    self.assertFalse(viewer._show_all_envs)

    self.assertFalse(_enable_native_show_all_envs_for_terrain_scan(viewer, enabled=False, num_envs=4))
    self.assertFalse(viewer._show_all_envs)

  def test_depth_debug_policy_uses_dynamic_env_idx_getter(self) -> None:
    calls = []
    env_idx = {"value": 2}
    vec_env = SimpleNamespace(
      get_obs_format=lambda: {"policy": {"depth_packet": (4,)}},
      unwrapped=SimpleNamespace(
        scene=SimpleNamespace(
          sensors={
            "camera": SimpleNamespace(image_shape=(2, 2)),
          }
        )
      ),
    )
    policy = _wrap_policy_with_depth_debug(
      lambda obs: obs,
      vec_env=vec_env,
      env_idx_getter=lambda: env_idx["value"],
      scale_up_vis=1,
    )
    observations = torch.zeros(4, 4)

    with patch(
      "instinct_mj.scripts.instinct_rl.play._show_debug_depth_image",
      side_effect=lambda *_args, **kwargs: calls.append(kwargs["env_idx"]),
    ):
      policy(observations)
      env_idx["value"] = 1
      policy(observations)

    self.assertEqual(calls, [2, 1])

  def test_depth_debug_reports_missing_camera(self) -> None:
    vec_env = SimpleNamespace(
      unwrapped=SimpleNamespace(scene=SimpleNamespace(sensors={}))
    )

    with self.assertRaisesRegex(ValueError, "camera"):
      _camera_image_shape(vec_env)

  def test_standing_terrain_cannot_trigger_route_success(self) -> None:
    command = object.__new__(PoseVelocityCommand)
    command._env = SimpleNamespace(
      num_envs=2,
      device="cpu",
      step_dt=0.02,
      episode_length_buf=torch.zeros(2, dtype=torch.long),
    )
    command.cfg = SimpleNamespace(
      velocity_control_stiffness=2.0,
      heading_control_stiffness=2.0,
      only_positive_lin_vel_x=True,
      ranges=SimpleNamespace(ang_vel_z=(-1.0, 1.0)),
      target_dis_threshold=0.4,
      lin_vel_threshold=0.0,
      ang_vel_threshold=0.0,
      route_state_enabled=True,
      success_upright_threshold=0.7,
      success_hold_time_s=0.1,
      stall_command_threshold=0.2,
      stall_min_progress=0.1,
    )
    command.robot = SimpleNamespace(
      data=SimpleNamespace(
        root_link_pos_w=torch.zeros(2, 3),
        root_link_quat_w=torch.tensor(
          [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        ),
        heading_w=torch.zeros(2),
        projected_gravity_b=torch.tensor(
          [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]
        ),
      )
    )
    command.pos_command_w = torch.zeros(2, 3)
    command.pos_command_b = torch.zeros(2, 3)
    command.vel_command_b = torch.zeros(2, 3)
    command.heading_command_w = torch.zeros(2)
    command.max_command_b = torch.tensor([[0.5, 0.0, 1.0], [0.0, 0.0, 0.0]])
    command.is_standing_env = torch.zeros(2, dtype=torch.bool)
    command.random_velocity_indices = torch.tensor([False, True])
    command.random_lin_vel_x = torch.zeros(2)
    command.random_lin_vel_y = torch.zeros(2)
    command.random_ang_vel_z = torch.zeros(2)
    command.initial_goal_distance = torch.zeros(2)
    command.goal_distance = torch.zeros(2)
    command.step_progress = torch.zeros(2)
    command.max_forward_progress = torch.zeros(2)
    command.goal_success = torch.zeros(2, dtype=torch.bool)
    command.just_succeeded = torch.zeros(2, dtype=torch.bool)
    command.stalled = torch.zeros(2, dtype=torch.bool)
    command.stall_steps = torch.zeros(2, dtype=torch.long)
    command.command_active_steps = torch.zeros(2, dtype=torch.long)
    command.success_time = torch.zeros(2)
    command._success_hold_steps = torch.zeros(2, dtype=torch.long)
    command._route_history_steps = torch.zeros(2, dtype=torch.long)
    command._route_state_initialized = torch.ones(2, dtype=torch.bool)
    command._stall_window_steps = 50
    command._goal_distance_history = torch.zeros(2, 50)
    command._goal_distance_history_index = 0

    for _ in range(5):
      command._update_command()

    torch.testing.assert_close(command.goal_success, torch.tensor([True, False]))

  def test_viewer_adapter_resets_recurrent_state_from_dones(self) -> None:
    dones = torch.tensor([True, False])
    vec_env = SimpleNamespace(
      num_envs=2,
      step=lambda _actions: (torch.zeros(2, 1), torch.zeros(2), dones, {}),
    )
    adapter = _ViewerEnvAdapter(vec_env)
    recorded = []
    adapter.set_policy_reset(lambda value: recorded.append(value.clone()))

    adapter.step(torch.zeros(2, 1))

    self.assertEqual(len(recorded), 1)
    torch.testing.assert_close(recorded[0], dones)


if __name__ == "__main__":
  unittest.main()
