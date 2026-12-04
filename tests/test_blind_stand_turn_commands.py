from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommand

import instinct_mj.tasks  # noqa: F401
from instinct_mj.tasks.registry import load_env_cfg, load_instinct_rl_cfg


class BlindStandTurnCommandsTest(unittest.TestCase):
  def test_sampling_and_partial_resampling(self) -> None:
    task = "Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-Shoe-StandTurn-v0"
    cfg = load_env_cfg(task).commands["base_velocity"]
    count = 20_000
    robot = SimpleNamespace(
      body_names=["pelvis"],
      data=SimpleNamespace(
        body_link_quat_w=torch.tensor([1., 0., 0., 0.]).expand(count, 1, 4)
      ),
    )
    env = SimpleNamespace(num_envs=count, device="cpu", scene={"robot": robot})
    command = cfg.build(env)
    ids = torch.arange(count)
    torch.manual_seed(42)
    command._resample_command(ids)
    command._update_command()
    standing = command.is_standing_env
    turning = (~standing) & (command.command[:, :2] == 0).all(dim=1)
    self.assertAlmostEqual(float(standing.float().mean()), .08, delta=.005)
    self.assertAlmostEqual(float(turning.float().mean()), .05, delta=.005)
    yaw = command.command[turning, 2]
    self.assertTrue(bool(((yaw.abs() >= .3) & (yaw.abs() <= .8)).all()))
    self.assertAlmostEqual(float((yaw > 0).float().mean()), .5, delta=.06)
    self.assertFalse(bool(command.is_heading_env[standing | turning].any()))
    self.assertTrue(bool((command.command[standing] == 0).all()))
    original = command.command.clone()
    original_standing = standing.clone()
    command._resample_command(ids[::2])
    self.assertTrue(torch.equal(command.command[1::2], original[1::2]))
    self.assertTrue(torch.equal(command.is_standing_env[1::2], original_standing[1::2]))

  def test_native_sampling_and_training_settings_preserved(self) -> None:
    base_task = "Instinct-Parkour-Target-Amp-G1-Aligned-Blind-Teacher-Shoe"
    base = load_env_cfg(base_task + "-v0")
    tuned = load_env_cfg(base_task + "-StandTurn-v0")
    self.assertEqual(base.commands["base_velocity"].rel_standing_envs, .05)
    self.assertEqual(base.commands["base_velocity"].in_place_turn_env_ratio, 0.)
    self.assertEqual(tuned.rewards, base.rewards)
    self.assertEqual(tuned.actions, base.actions)
    self.assertEqual(tuned.events, base.events)
    self.assertEqual(tuned.curriculum, base.curriculum)
    cfg = base.commands["base_velocity"]
    env = SimpleNamespace(
      num_envs=64, device="cpu", scene={"robot": SimpleNamespace(body_names=["pelvis"])}
    )
    command = cfg.build(env)
    reference = UniformVelocityCommand(cfg, env)
    torch.manual_seed(42)
    command._resample_command(torch.arange(64))
    torch.manual_seed(42)
    reference._resample_command(torch.arange(64))
    self.assertTrue(torch.equal(command.command, reference.command))
    self.assertTrue(torch.equal(command.is_standing_env, reference.is_standing_env))
    agent = load_instinct_rl_cfg(base_task + "-StandTurn-v0")
    self.assertFalse(agent.resume)
    self.assertEqual(agent.algorithm.amp_task_reward_lerp, .75)
    self.assertEqual(agent.experiment_name, "g1_parkour_aligned_blind_teacher_shoe_stand_turn")


if __name__ == "__main__":
  unittest.main()
