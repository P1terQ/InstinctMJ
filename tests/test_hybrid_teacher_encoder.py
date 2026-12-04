from __future__ import annotations

import copy
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import yaml
from instinct_rl import modules

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl.hybrid_student import HybridTeacherStudentRunner
from instinct_mj.tasks.registry import load_instinct_rl_cfg
from instinct_mj.tasks.parkour.config.g1.agents.instinct_rl_hybrid_ablation_cfg import HYBRID_ABLATION_TASKS


class TeacherEncoderStudentTest(unittest.TestCase):
  def test_registered_ablation_configs_only_change_intended_factors(self) -> None:
    baseline = load_instinct_rl_cfg(HYBRID_ABLATION_TASKS["full"]).to_dict()
    for variant, task in HYBRID_ABLATION_TASKS.items():
      candidate = load_instinct_rl_cfg(task).to_dict()
      self.assertEqual(candidate["algorithm"]["transfer_blind_policy"], variant not in ("plain_dual", "no_blind_transfer"))
      self.assertEqual(candidate["algorithm"]["transfer_depth_encoder"], variant not in ("plain_dual", "no_depth_transfer"))
      expected = copy.deepcopy(baseline)
      expected["experiment_name"] = candidate["experiment_name"]
      expected["run_name"] = candidate["run_name"]
      for key in ("transfer_blind_policy", "transfer_depth_encoder"):
        expected["algorithm"][key] = candidate["algorithm"][key]
      if variant == "no_teacher_episodes":
        expected["algorithm"]["depth_teacher_episode_fraction"] = 0.0
      if variant == "no_temporal":
        expected["algorithm"]["temporal_distillation_coef"] = 0.0
      self.assertEqual(candidate, expected)

  def test_two_teacher_initialization_preserves_features_and_trains_encoder(self) -> None:
    self.addCleanup(torch.set_rng_state, torch.get_rng_state())
    torch.manual_seed(7)
    obs_format = {
      "policy": {"base_ang_vel": (6,), "depth_image": (8, 18, 32)},
      "critic": {"base_lin_vel": (3,), "base_ang_vel": (6,), "depth_image": (8, 18, 32)},
    }
    cfg = load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0")
    cfg.policy.actor_hidden_dims = cfg.policy.critic_hidden_dims = (16, 8)
    blind_policy = {
      "class_name": "instinct_mj.rl.hybrid_student:HybridDepthStudent",
      "blind_mode": True,
      "depth_latent_size": 4,
      "actor_hidden_dims": [16, 8], "critic_hidden_dims": [16, 8],
    }
    encoder = {
      "class_name": "Conv2dHeadModel", "component_names": ["depth_image"],
      "takeout_input_components": True, "output_size": 4,
      "channels": [4], "kernel_sizes": [3], "strides": [1],
      "paddings": [1], "hidden_sizes": [8, 8], "nonlinearity": "ReLU", "use_maxpool": True,
    }
    depth_policy = {
      "class_name": "EncoderMoEActorCritic", "num_moe_experts": 2,
      "actor_hidden_dims": [16, 8], "critic_hidden_dims": [16, 8],
      "encoder_configs": {"depth_encoder": copy.deepcopy(encoder)},
      "critic_encoder_configs": {"depth_encoder": copy.deepcopy(encoder)},
    }
    with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
      checkpoints = {}
      states = {}
      for name, policy in (("blind", blind_policy), ("depth", depth_policy)):
        model_cfg = copy.deepcopy(policy)
        model = modules.build_actor_critic(model_cfg.pop("class_name"), model_cfg, obs_format, 29, 1)
        state = {"model_state_dict": model.state_dict()}
        for group, segments in obs_format.items():
          size = sum(math.prod(shape) for shape in segments.values())
          norm = modules.EmpiricalNormalization(size)
          norm._mean.normal_(mean=0.2 if name == "depth" else -0.2)
          norm._std.uniform_(0.5, 2.0)
          norm._var.copy_(norm._std.square())
          norm.count.fill_(100)
          state[f"{group}_normalizer_state_dict"] = norm.state_dict()
        states[name] = state
        run = Path(temp) / name
        (run / "params").mkdir(parents=True)
        (run / "params" / "agent.yaml").write_text(yaml.safe_dump({
          "policy": policy,
          "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        }))
        checkpoints[name] = str(run / "model.pt")
        torch.save(state, checkpoints[name])
      cfg.algorithm.blind_teacher_checkpoint = checkpoints["blind"]
      cfg.algorithm.student_initialization_checkpoint = checkpoints["blind"]
      cfg.algorithm.depth_teacher_checkpoint = checkpoints["depth"]
      cfg.num_steps_per_env = 2
      env = SimpleNamespace(
        get_obs_format=lambda: obs_format, num_actions=29, num_rewards=1, num_envs=2,
        reset=lambda: (None, None),
      )
      runner = HybridTeacherStudentRunner(env, cfg.to_dict(), device="cpu")
      student = runner.alg.actor_critic
      teacher = runner.alg.depth_teacher

      for group in ("policy", "critic"):
        segments = obs_format[group]
        size = sum(math.prod(shape) for shape in segments.values())
        raw = torch.randn(2, size)
        normalizer = runner.normalizers[group]
        normalizer.train()
        mean_before = normalizer.mean.clone()
        normalized = normalizer(raw)
        torch.testing.assert_close(normalizer.mean, mean_before)
        critic = group == "critic"
        proprio_size = student.critic_proprio_dim if critic else student.policy_proprio_dim
        depth_state = states["depth"][f"{group}_normalizer_state_dict"]
        blind_state = states["blind"][f"{group}_normalizer_state_dict"]
        expected = (raw - depth_state["_mean"]) / (depth_state["_std"] + normalizer.eps)
        blind_normalized = (raw - blind_state["_mean"]) / (blind_state["_std"] + normalizer.eps)
        torch.testing.assert_close(normalized[:, :proprio_size], blind_normalized[:, :proprio_size])
        features = student._features(normalized, critic=critic)[1]
        teacher_encoders = teacher.critic_encoders if critic else teacher.encoders
        expected_features = teacher_encoders._parallel_blocks["depth_encoder"](
          expected[:, proprio_size:].reshape(-1, 8, 18, 32)
        )
        torch.testing.assert_close(features, expected_features)
        backbone = student.critic if critic else student.actor
        for key, value in backbone.state_dict().items():
          original = states["blind"]["model_state_dict"][f"{'critic' if critic else 'actor'}.{key}"]
          if key == "0.weight":
            torch.testing.assert_close(value[:, :proprio_size], original[:, :proprio_size])
            self.assertGreater(value[:, proprio_size:].abs().sum().item(), 0.0)
          else:
            torch.testing.assert_close(value, original)
        output = student.evaluate(normalized) if critic else student.act_inference(normalized)
        blind = runner.alg.blind_teacher
        expected_output = blind.evaluate(blind_normalized) if critic else blind.act_inference(blind_normalized)
        self.assertLess((output - expected_output).abs().max().item(), 0.01)
        output.square().mean().backward()
        encoder_module = student.critic_depth_encoder if critic else student.depth_encoder
        self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder_module.parameters()), 0.0)
      self.assertIsNone(student.last_attention)
      self.assertEqual(runner.alg.dagger_replay_capacity, 0)
      self.assertEqual(runner.alg.depth_teacher_episode_fraction, 0.25)
      checkpoint = str(Path(temp) / "student.pt")
      saved_model = copy.deepcopy(student.state_dict())
      saved_norm = copy.deepcopy(runner.normalizers["policy"].state_dict())
      runner.save(checkpoint)
      with torch.no_grad():
        student.actor[0].weight.zero_()
        runner.normalizers["policy"]._mean.zero_()
      runner.load(checkpoint)
      for key, value in saved_model.items():
        torch.testing.assert_close(student.state_dict()[key], value)
      for key, value in saved_norm.items():
        torch.testing.assert_close(runner.normalizers["policy"].state_dict()[key], value)

      # Transfer factors change weights only; normalization, exploration and
      # network shapes stay matched across all four factorial cells.
      cfg.algorithm.student_normalization_checkpoint = checkpoints["blind"]
      variants = {}
      for blind_transfer, depth_transfer in ((True, True), (True, False), (False, True), (False, False)):
        torch.manual_seed(19)
        cfg.algorithm.transfer_blind_policy = blind_transfer
        cfg.algorithm.transfer_depth_encoder = depth_transfer
        candidate = HybridTeacherStudentRunner(env, cfg.to_dict(), device="cpu")
        policy = candidate.alg.actor_critic
        variants[blind_transfer, depth_transfer] = candidate
        torch.testing.assert_close(policy.std, states["blind"]["model_state_dict"]["std"])
        for group in ("policy", "critic"):
          for key, value in candidate.normalizers[group].state_dict().items():
            torch.testing.assert_close(value, runner.normalizers[group].state_dict()[key])
        actor_transferred = torch.equal(policy.actor[-1].weight, runner.alg.blind_teacher.actor[-1].weight)
        self.assertEqual(actor_transferred, blind_transfer)
        encoder_transferred = all(torch.equal(v, teacher.encoders._parallel_blocks["depth_encoder"].state_dict()[k])
                                  for k, v in policy.depth_encoder.state_dict().items())
        self.assertEqual(encoder_transferred, depth_transfer)
        raw = torch.randn(2, sum(math.prod(s) for s in obs_format["policy"].values()))
        policy.act_inference(candidate.normalizers["policy"](raw)).square().mean().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in policy.depth_encoder.parameters()), 0.0)
      random_actor = variants[False, False].alg.actor_critic.actor
      for k, v in random_actor.state_dict().items():
        torch.testing.assert_close(v, variants[False, True].alg.actor_critic.actor.state_dict()[k])
      random_encoder = variants[False, False].alg.actor_critic.depth_encoder
      for k, v in random_encoder.state_dict().items():
        torch.testing.assert_close(v, variants[True, False].alg.actor_critic.depth_encoder.state_dict()[k])


if __name__ == "__main__":
  unittest.main()
