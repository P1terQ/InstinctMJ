from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from instinct_rl.algorithms.ppo import PPO

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl.hybrid_student import HybridActionLabelRollout, HybridTeacherPPO


class HybridTeacherEpisodeTest(unittest.TestCase):
  def test_teacher_assignment_persists_until_reset_and_excludes_blind(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.depth_teacher_episode_fraction = 1.0
    algorithm.device = "cpu"
    algorithm._teacher_episode_mask = None
    algorithm.transition = SimpleNamespace()
    routes = [torch.tensor([[1.0], [0.0], [1.0]]), torch.tensor([[1.0], [0.0], [1.0]])]
    depth_action = torch.ones(3, 2)

    def teacher_actions(_obs):
      return torch.zeros_like(depth_action), depth_action, routes.pop(0), torch.zeros(3, 1, dtype=torch.long)

    algorithm._teacher_actions = teacher_actions
    observations = torch.zeros(3, 2)
    student_action = torch.full_like(depth_action, 2.0)
    with patch.object(PPO, "act", return_value=student_action), patch.object(PPO, "process_env_step"):
      actions = algorithm.act(observations, observations)
      torch.testing.assert_close(actions, torch.tensor([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]]))
      torch.testing.assert_close(algorithm.transition.student_action_mask[:, 0], torch.tensor([False, True, False]))
      algorithm.process_env_step(None, torch.tensor([0, 1, 0]), None, None, None)
      actions = algorithm.act(observations, observations)
      torch.testing.assert_close(actions, torch.tensor([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]]))

  def test_zero_fraction_retains_student_actions(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.depth_teacher_episode_fraction = 0.0
    algorithm._teacher_episode_mask = None
    algorithm.transition = SimpleNamespace()
    algorithm._teacher_actions = lambda obs: (
      torch.zeros(2, 2), torch.ones(2, 2), torch.ones(2, 1), torch.ones(2, 1, dtype=torch.long)
    )
    student_action = torch.full((2, 2), 2.0)
    with patch.object(PPO, "act", return_value=student_action):
      actions = algorithm.act(torch.zeros(2, 2), torch.zeros(2, 2))
    torch.testing.assert_close(actions, student_action)
    self.assertTrue(algorithm.transition.student_action_mask.all())

  def test_teacher_assignment_is_redrawn_only_for_finished_episodes(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.depth_teacher_episode_fraction = 0.25
    algorithm.device = "cpu"
    algorithm._teacher_episode_mask = None
    algorithm.transition = SimpleNamespace()
    algorithm._teacher_actions = lambda obs: (
      torch.zeros(2, 2), torch.ones(2, 2), torch.ones(2, 1), torch.ones(2, 1, dtype=torch.long)
    )
    observations = torch.zeros(2, 2)
    with (
      patch.object(PPO, "act", return_value=torch.full((2, 2), 2.0)),
      patch.object(PPO, "process_env_step"),
      patch("torch.rand_like", return_value=torch.tensor([[0.1], [0.9]])),
      patch("torch.rand", return_value=torch.tensor([0.1])),
    ):
      algorithm.act(observations, observations)
      torch.testing.assert_close(algorithm._teacher_episode_mask[:, 0], torch.tensor([True, False]))
      algorithm.process_env_step(None, torch.tensor([0, 1]), None, None, None)
      torch.testing.assert_close(algorithm._teacher_episode_mask[:, 0], torch.tensor([True, True]))
      algorithm.act(observations, observations)
      torch.testing.assert_close(algorithm.transition.student_action_mask[:, 0], torch.tensor([False, False]))

  def test_advantage_normalization_uses_only_student_steps(self) -> None:
    storage = HybridActionLabelRollout(2, 2, [1], [1], [1], device="cpu")
    storage.rewards[:, 0, 0] = torch.tensor([1.0, 3.0])
    storage.rewards[:, 1, 0] = 100.0
    storage.dones.fill_(1)
    storage.student_action_mask[:, 1] = False
    storage.compute_returns(torch.zeros(2, 1), gamma=0.99, lam=0.95)
    torch.testing.assert_close(storage.advantages[:, 0, 0], torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(storage.advantages[:, 1, 0], torch.zeros(2))

  def test_ppo_receives_only_student_rows_but_distillation_sees_all_rows(self) -> None:
    storage = HybridActionLabelRollout(2, 2, [2], [2], [2], device="cpu")
    storage.observations[:, 0] = 1.0
    storage.observations[:, 1] = 2.0
    storage.depth_action_labels.fill_(1.0)
    storage.depth_route_labels.fill_(1.0)
    storage.terrain_group_labels.fill_(1)
    storage.student_action_mask[:, 1] = False
    batch = storage.get_minibatch_from_selection(
      torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])
    )
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.actor_critic = SimpleNamespace()
    algorithm.actor_critic.act = lambda obs: setattr(algorithm.actor_critic, "action_mean", obs)
    algorithm.actor_critic.last_visual_mass = torch.zeros(4, 1)
    algorithm.device = "cpu"
    algorithm.disagreement_action_dim = 1
    algorithm.terrain_balanced_distillation = False
    algorithm._disagreement_ema = torch.ones(5)
    algorithm._adaptive_supervision = lambda disagreement, route, group, **kwargs: (
      torch.zeros_like(disagreement), torch.ones_like(disagreement)
    )
    algorithm._distillation_coefs = lambda: (1.0, 1.0)
    algorithm.distillation_loss_coef = 1.0
    algorithm.temporal_distillation_coef = 0.1
    algorithm.attention_off_coef = 0.0
    algorithm.attention_on_coef = 0.0
    algorithm.attention_sparsity_coef = 0.0
    algorithm.attention_min_visual_mass = 0.0
    algorithm._dagger_replay_size = 0

    ppo_batches = []
    def ppo_losses(_algorithm, ppo_batch):
      ppo_batches.append(ppo_batch)
      return {"surrogate_loss": torch.tensor(1.0)}, {}, {}

    with patch.object(PPO, "compute_losses", ppo_losses):
      losses, _, stats = algorithm.compute_losses(batch)
    self.assertEqual(ppo_batches[0].obs.shape[0], 2)
    torch.testing.assert_close(ppo_batches[0].obs, torch.ones(2, 2))
    self.assertAlmostEqual(float(stats["hybrid_teacher_executed_fraction"]), 0.5)
    self.assertAlmostEqual(float(losses["hybrid_depth_distillation_loss"]), 0.5)

  def test_dagger_replay_collects_only_student_parkour_states_and_wraps(self) -> None:
    algorithm = HybridTeacherPPO.__new__(HybridTeacherPPO)
    algorithm.dagger_replay_capacity = 3
    algorithm.dagger_replay_samples_per_iteration = 3
    algorithm._dagger_replay_observations = None
    algorithm._dagger_replay_actions = None
    algorithm._dagger_replay_size = 0
    algorithm._dagger_replay_cursor = 0
    storage = SimpleNamespace(
      observations=torch.tensor([[[1.0], [2.0], [3.0], [4.0]]]),
      depth_action_labels=torch.tensor([[[11.0], [12.0], [13.0], [14.0]]]),
      depth_route_labels=torch.tensor([[[1.0], [1.0], [0.0], [1.0]]]),
      student_action_mask=torch.tensor([[[True], [False], [True], [True]]]),
    )
    algorithm.storage = storage
    algorithm._append_dagger_replay()
    self.assertEqual(algorithm._dagger_replay_size, 2)
    self.assertEqual(algorithm._dagger_replay_cursor, 2)
    self.assertEqual(set(algorithm._dagger_replay_observations[:2, 0].tolist()), {1.0, 4.0})
    storage.observations += 10.0
    storage.depth_action_labels += 10.0
    algorithm._append_dagger_replay()
    self.assertEqual(algorithm._dagger_replay_size, 3)
    self.assertEqual(algorithm._dagger_replay_cursor, 1)
    retained = set(algorithm._dagger_replay_observations[:, 0].tolist())
    self.assertTrue({11.0, 14.0}.issubset(retained))
    self.assertEqual(len(retained & {1.0, 4.0}), 1)
    torch.testing.assert_close(algorithm._dagger_replay_actions, algorithm._dagger_replay_observations + 10.0)


if __name__ == "__main__":
  unittest.main()
