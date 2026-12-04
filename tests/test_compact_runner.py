from __future__ import annotations

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import mjlab  # noqa: F401  # Load task entry points before importing runner extensions.
import torch
from instinct_rl.runners import OnPolicyRunner

from instinct_mj.rl.compact_runner import CompactOnPolicyRunner, _parkour_rows


class CompactRunnerTest(unittest.TestCase):
  def test_parkour_rows_average_episode_snapshots(self) -> None:
    ep_infos = [
      {
        "Episode_Monitor/parkour_square_gaps_success_rate": torch.tensor(0.25),
        "Episode_Monitor/parkour_square_gaps_forward_progress": 1.5,
        "Episode_Monitor/parkour_square_gaps_max_forward_progress": 1.75,
        "Episode_Monitor/parkour_square_gaps_episode_count": 20.0,
      },
      {
        "Episode_Monitor/parkour_square_gaps_success_rate": torch.tensor(0.75),
        "Episode_Monitor/parkour_square_gaps_forward_progress": 2.5,
        "Episode_Monitor/parkour_square_gaps_max_forward_progress": 2.75,
        "Episode_Monitor/parkour_square_gaps_episode_count": 40.0,
      },
    ]

    rows = _parkour_rows(ep_infos)

    self.assertEqual(set(rows), {"square_gaps"})
    self.assertAlmostEqual(rows["square_gaps"]["success_rate"], 0.5)
    self.assertAlmostEqual(rows["square_gaps"]["forward_progress"], 2.0)
    self.assertAlmostEqual(rows["square_gaps"]["max_forward_progress"], 2.25)
    self.assertAlmostEqual(rows["square_gaps"]["episode_count"], 30.0)

  def test_log_keeps_parent_logging_and_suppresses_verbose_terminal_output(self) -> None:
    runner = object.__new__(CompactOnPolicyRunner)
    runner.current_learning_iteration = 10
    runner.num_steps_per_env = 24
    runner.tot_time = 100.0
    runner.tot_timesteps = 122_880
    runner.env = SimpleNamespace(num_envs=512)
    runner.alg = SimpleNamespace(
      learning_rate=1.0e-3,
      actor_critic=SimpleNamespace(action_std=torch.ones(12)),
    )
    runner.is_mp_rank_other_process = lambda: False
    locs = {
      "collection_time": 1.0,
      "learn_time": 1.0,
      "start_iter": 0,
      "tot_iter": 100,
      "rewbuffer": [[1.0, 3.0]],
      "lenbuffer": [50, 70],
      "losses": {
        "surrogate_loss": torch.tensor(-0.01),
        "value_loss": torch.tensor(0.2),
      },
      "ep_infos": [],
    }

    with mock.patch.object(OnPolicyRunner, "log", side_effect=lambda *args, **kwargs: print("verbose")) as parent_log:
      output = io.StringIO()
      with contextlib.redirect_stdout(output):
        runner.log(locs)

    parent_log.assert_called_once()
    self.assertNotIn("verbose", output.getvalue())
    self.assertIn("Iteration 10/100", output.getvalue())
    self.assertIn("reward 2.000", output.getvalue())


if __name__ == "__main__":
  unittest.main()
