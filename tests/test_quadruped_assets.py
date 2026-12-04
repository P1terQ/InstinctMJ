from __future__ import annotations

import unittest

from instinct_mj.assets.unitree_quadrupeds import get_a2_robot_cfg, get_go2_robot_cfg
from instinct_mj.tasks.parkour.config.quadruped.agents import (
  A2DepthParkourRunnerCfg,
  Go2DepthParkourRunnerCfg,
)
from instinct_mj.tasks.parkour.config.g1.agents.instinct_rl_belief_cfg import G1DepthBeliefRunnerCfg


class QuadrupedAssetsTest(unittest.TestCase):
  def test_quadruped_mjcf_assets_compile(self) -> None:
    go2_cfg = get_go2_robot_cfg()
    a2_cfg = get_a2_robot_cfg()
    self.assertEqual(go2_cfg.spec_fn().compile().nq, 19)
    self.assertEqual(a2_cfg.spec_fn().compile().nq, 19)
    self.assertEqual(len(go2_cfg.articulation.actuators), 3)
    self.assertEqual(len(a2_cfg.articulation.actuators), 3)

  def test_belief_runner_config_exposes_custom_policy_parameters(self) -> None:
    go2 = Go2DepthParkourRunnerCfg().to_dict()
    a2 = A2DepthParkourRunnerCfg().to_dict()

    self.assertTrue(go2["policy"]["class_name"].endswith(":PoseAlignedBeliefActorCritic"))
    self.assertEqual(go2["policy"]["depth_packet_component_name"], "depth_packet")
    self.assertEqual(a2["policy"]["depth_packet_component_name"], "depth_packet")
    self.assertEqual(go2["policy"]["depth_range"], [0.0, 2.0])
    self.assertEqual(go2["policy"]["memory_x_range"], [-0.4, 2.1])
    self.assertEqual(go2["policy"]["memory_y_range"], [-1.0, 1.0])
    self.assertEqual(go2["policy"]["memory_height"], 20)
    self.assertEqual(go2["policy"]["memory_width"], 26)
    self.assertEqual(go2["algorithm"]["learning_rate"], 2.0e-4)
    self.assertEqual(go2["max_iterations"], 50_000)
    self.assertEqual(go2["normalizers"], {})

  def test_g1_belief_runner_keeps_amp_and_dynamic_camera_geometry(self) -> None:
    g1 = G1DepthBeliefRunnerCfg().to_dict()

    self.assertEqual(g1["algorithm"]["class_name"], "WasabiPPO")
    self.assertEqual(g1["policy"]["depth_packet_component_name"], "depth_packet")
    self.assertEqual(g1["policy"]["depth_image_shape"], [18, 32])
    self.assertEqual(g1["policy"]["camera_image_shape"], [36, 64])
    self.assertEqual(g1["policy"]["camera_crop"], [18, 0, 16, 16])
    self.assertEqual(g1["policy"]["depth_range"], [0.0, 2.0])
    self.assertEqual(g1["algorithm"]["learning_rate"], 1.0e-3)
    self.assertEqual(g1["normalizers"], {})
