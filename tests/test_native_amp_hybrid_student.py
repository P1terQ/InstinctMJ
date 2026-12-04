from __future__ import annotations

import copy
import io
import math
from collections import OrderedDict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import yaml
from instinct_rl import modules

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl.hybrid_student import HybridTeacherPPO, HybridTeacherStudentRunner
from instinct_mj.tasks.registry import load_env_cfg, load_instinct_rl_cfg


TASK = "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0"


class NativeAmpHybridStudentTest(unittest.TestCase):
  def test_parkour_matches_depth_teacher_and_preserves_rough_curriculum(self) -> None:
    from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
      instinct_g1_parkour_amp_shoe_edge_curriculum_cfg,
      instinct_g1_parkour_hybrid_recovery_cfg,
    )

    depth = instinct_g1_parkour_amp_shoe_edge_curriculum_cfg(play=False)
    original = instinct_g1_parkour_hybrid_recovery_cfg(play=False)
    rough_names = ("perlin_rough", "perlin_rough_stand")
    teacher_terms = depth.scene.terrain.terrain_generator.sub_terrains
    teacher_total = sum(v.proportion for k, v in teacher_terms.items() if k not in rough_names)
    for play in (False, True):
      cfg = load_env_cfg(TASK, play=play)
      terms = cfg.scene.terrain.terrain_generator.sub_terrains
      self.assertEqual(set(terms), set(teacher_terms))
      self.assertAlmostEqual(sum(v.proportion for k, v in terms.items() if k not in rough_names), .7)
      for name in rough_names:
        self.assertEqual(terms[name], original.scene.terrain.terrain_generator.sub_terrains[name])
      for name, teacher_term in teacher_terms.items():
        if name in rough_names:
          continue
        expected = copy.deepcopy(teacher_term)
        expected.proportion *= .7 / teacher_total
        self.assertEqual(terms[name], expected)
        self.assertEqual(cfg.commands["base_velocity"].velocity_ranges[name], depth.commands["base_velocity"].velocity_ranges[name])
      # Check the actual column allocation, not only the configured proportions.
      cumulative = []
      for term in terms.values():
        cumulative.append((cumulative[-1] if cumulative else 0.) + term.proportion)
      columns = cfg.scene.terrain.terrain_generator.num_cols
      selected = [next(i for i, p in enumerate(cumulative) if col / columns + .001 < p) for col in range(columns)]
      self.assertEqual(set(selected), set(range(len(terms))))
      self.assertAlmostEqual(sum(i < 2 for i in selected) / columns, .3)
      self.assertEqual(cfg.commands["base_velocity"].random_velocity_ranges, original.commands["base_velocity"].random_velocity_ranges)
    agent = load_instinct_rl_cfg(TASK)
    self.assertEqual(agent.algorithm.command_curriculum_start_iteration, 10000)
    self.assertEqual(agent.algorithm.command_curriculum_end_iteration, 20000)

  def test_new_parkour_terrains_use_depth_labels_except_recovery(self) -> None:
    command = SimpleNamespace(terrain_name_indices={
      "step": torch.tensor([True, False, False, True]),
      "hf_pyramid_slope": torch.tensor([False, True, False, False]),
      "perlin_rough": torch.tensor([False, False, True, False]),
    })
    env = SimpleNamespace(
      command_manager=SimpleNamespace(get_term=lambda _: command),
      termination_manager=SimpleNamespace(_recovery_env_mask=torch.tensor([False, False, False, True])),
    )
    alg = SimpleNamespace(
      student_policy_normalizer=None, convert_depth_action_scale=False,
      blind_normalizer=None, depth_normalizer=None, actor_critic=SimpleNamespace(),
      _blind_observation=lambda obs: obs,
      blind_teacher=SimpleNamespace(act_inference=lambda obs: torch.zeros(len(obs), 29)),
      depth_teacher=SimpleNamespace(act_inference=lambda obs: torch.ones(len(obs), 29)),
      env=env,
    )
    _, _, route, group = HybridTeacherPPO._teacher_actions(alg, torch.zeros(4, 1))
    self.assertEqual(route[:, 0].tolist(), [1., 1., 0., 0.])
    self.assertEqual(group[:, 0].tolist(), [3, 4, 0, 0])

  def test_task_uses_shoes_native_scale_and_requested_teachers(self) -> None:
    cfg = load_env_cfg(TASK)
    agent = load_instinct_rl_cfg(TASK)
    self.assertEqual(cfg.scene.entities["robot"].spec_fn.__name__, "_parkour_g1_with_shoe_spec")
    self.assertAlmostEqual(cfg.actions["joint_pos"].scale[".*_hip_pitch_joint"], .35066146637882434)
    term = cfg.observations["policy"].terms["amp_proprio"]
    self.assertEqual(term.history_length, 4)
    self.assertEqual(len(term.noise.n_max), 96)
    self.assertEqual(agent.policy.actor_hidden_dims, (512, 256, 128))
    self.assertTrue(agent.algorithm.convert_depth_action_scale)
    self.assertTrue(agent.algorithm.blind_teacher_checkpoint.endswith("amp-aligned-v2/model_42500.pt"))
    self.assertTrue(agent.algorithm.depth_teacher_checkpoint.endswith("11-7-stumblevolume-tuneslope/model_28000.pt"))
    self.assertFalse(Path(agent.algorithm.blind_teacher_checkpoint).is_absolute())
    self.assertFalse(Path(agent.algorithm.depth_teacher_checkpoint).is_absolute())

  def test_native_actor_transfer_normalizers_encoder_updates_and_reload(self) -> None:
    self.addCleanup(torch.set_rng_state, torch.get_rng_state())
    torch.manual_seed(42)
    teacher_format = {
      "policy": OrderedDict(actions=(232,), depth_image=(8, 18, 32)),
      "critic": OrderedDict(actions=(232,), depth_image=(8, 18, 32)),
    }
    obs_format = copy.deepcopy(teacher_format)
    obs_format["policy"]["amp_proprio"] = (384,)
    blind_format = {"policy": {"amp_proprio": (384,)}, "critic": {"blind_privileged": (864,)}}
    encoder = {
      "class_name": "Conv2dHeadModel", "component_names": ["depth_image"],
      "takeout_input_components": True, "output_size": 4,
      "channels": [4], "kernel_sizes": [3], "strides": [1], "paddings": [1],
      "hidden_sizes": [8, 8], "nonlinearity": "ReLU", "use_maxpool": True,
    }
    blind_policy = {
      "class_name": "ActorCritic", "actor_hidden_dims": [512, 256, 128],
      "critic_hidden_dims": [16, 8], "activation": "elu",
    }
    depth_policy = {
      "class_name": "EncoderMoEActorCritic", "num_moe_experts": 2,
      "actor_hidden_dims": [16, 8], "critic_hidden_dims": [16, 8],
      "encoder_configs": {"depth_encoder": encoder},
      "critic_encoder_configs": {"depth_encoder": copy.deepcopy(encoder)},
    }
    with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
      checkpoints = {}
      for name, policy, segments in (
        ("blind", blind_policy, blind_format), ("depth", depth_policy, teacher_format)
      ):
        args = copy.deepcopy(policy)
        model = modules.build_actor_critic(args.pop("class_name"), args, segments, 29, 1)
        if name == "depth":
          # Keep the tiny synthetic encoder's ReLUs active for the gradient check.
          with torch.no_grad():
            for block in (model.encoders, model.critic_encoders):
              for layer in block.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                  layer.weight.uniform_(.01, .03)
                  layer.bias.fill_(.1)
        state = {"model_state_dict": model.state_dict()}
        for group, terms in segments.items():
          norm = modules.EmpiricalNormalization(sum(math.prod(s) for s in terms.values()))
          norm._mean.normal_()
          norm._std.uniform_(.5, 2.)
          norm._var.copy_(norm._std.square())
          norm.count.fill_(100)
          state[group + "_normalizer_state_dict"] = norm.state_dict()
        root = Path(temp) / name
        (root / "params").mkdir(parents=True)
        (root / "params/agent.yaml").write_text(yaml.safe_dump({
          "policy": policy, "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        }))
        checkpoints[name] = str(root / "model.pt")
        torch.save(state, checkpoints[name])
      cfg = load_instinct_rl_cfg(TASK)
      cfg.policy.critic_hidden_dims = (16, 8)
      cfg.algorithm.blind_teacher_checkpoint = checkpoints["blind"]
      cfg.algorithm.student_initialization_checkpoint = checkpoints["blind"]
      cfg.algorithm.depth_teacher_checkpoint = checkpoints["depth"]
      cfg.algorithm.convert_depth_action_scale = False
      cfg.num_steps_per_env = 2
      env = SimpleNamespace(
        get_obs_format=lambda: obs_format, num_actions=29, num_rewards=1, num_envs=2,
        reset=lambda: (None, None),
      )
      runner = HybridTeacherStudentRunner(env, cfg.to_dict(), device="cpu")
      alg = runner.alg
      student = alg.actor_critic
      size = sum(math.prod(s) for s in obs_format["policy"].values())
      raw = torch.randn(2, size)
      normalized = runner.normalizers["policy"](raw)
      expected = alg.blind_teacher.act_inference(alg.blind_normalizer(raw[:, -384:]))
      torch.testing.assert_close(student.act_inference(normalized), expected, atol=1e-6, rtol=1e-5)
      torch.testing.assert_close(alg._blind_observation(raw), raw[:, -384:])
      torch.testing.assert_close(normalized[:, -384:], alg.blind_normalizer(raw[:, -384:]))
      torch.testing.assert_close(normalized[:, :-384], alg.depth_normalizer(raw[:, :-384]))
      for key, value in student.depth_encoder.state_dict().items():
        torch.testing.assert_close(value, alg.depth_teacher.encoders._parallel_blocks["depth_encoder"].state_dict()[key])
      optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
      for step in range(2):
        optimizer.zero_grad()
        student.act_inference(normalized).square().mean().backward()
        if step == 1:
          self.assertGreater(sum(p.grad.abs().sum().item() for p in student.depth_encoder.parameters()), 0.)
        optimizer.step()
      checkpoint = str(Path(temp) / "student.pt")
      before = student.act_inference(normalized).detach().clone()
      runner.save(checkpoint)
      with torch.no_grad():
        student.actor[0].weight.zero_()
      runner.load(checkpoint)
      torch.testing.assert_close(student.act_inference(normalized), before)


if __name__ == "__main__":
  unittest.main()
