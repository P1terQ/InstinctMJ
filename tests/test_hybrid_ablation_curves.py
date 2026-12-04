"""Validate training-seed aggregation without running a physics simulation."""
from __future__ import annotations

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from instinct_mj.scripts.instinct_rl.evaluate_hybrid_ablation_curves import main
from instinct_mj.tasks.parkour.config.g1.agents.instinct_rl_hybrid_ablation_cfg import (
  HYBRID_ABLATION_TASKS,
  g1_parkour_hybrid_ablation_instinct_rl_cfg,
)


class AblationCurvesTest(unittest.TestCase):
  def test_three_training_seeds_are_aggregated_and_partial_seed_cells_are_not(self) -> None:
    with TemporaryDirectory() as temp:
      root = Path(temp)
      output = root / "evaluation"
      runs = []
      for seed in (42, 43, 44):
        run = root / f"train{seed}"
        (run / "params").mkdir(parents=True)
        cfg = g1_parkour_hybrid_ablation_instinct_rl_cfg("full").to_dict()
        cfg["seed"] = seed
        (run / "params/agent.yaml").write_text(yaml.safe_dump(cfg))
        (run / "params/env.yaml").write_text(yaml.safe_dump({"seed": seed, "scene": {"num_envs": 2048}, "runtime": {"device": f"cuda:{seed % 2}"}}))
        checkpoint = run / "model_2000.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint-not-a-model")
        runs.append({"variant": "full", "seed": seed, "run_dir": str(run)})
        dest = output / "full" / f"seed{seed}" / "iteration2000" / "parkour"
        dest.mkdir(parents=True)
        manifest = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "num_envs": 2,
                    "arguments": {"checkpoint": str(checkpoint), "task": HYBRID_ABLATION_TASKS["full"],
                                  "policy": "student", "mode": "parkour", "seeds": [42], "repeats": 8,
                                  "terrain_seed": 20261028, "depth_mode": "normal", "yaw_deg": None, "parkour_push": 0.0}}
        (dest / "parkour_student_manifest.json").write_text(json.dumps(manifest))
        with (dest / "parkour_student_episodes.csv").open("w") as stream:
          writer = csv.DictWriter(stream, fieldnames=["seed", "env_id", "route_success"])
          writer.writeheader()
          writer.writerows([{"seed": 42, "env_id": 0, "route_success": seed != 42},
                            {"seed": 42, "env_id": 1, "route_success": seed == 44}])
      spec = root / "runs.json"
      spec.write_text(json.dumps({"runs": runs}))
      argv = ["curves", "--runs", str(spec), "--output", str(output), "--iterations", "2000", "--modes", "parkour", "--eval-seeds", "42"]
      with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
        main()
      summaries = json.loads((output / "curve_summary.json").read_text())
      self.assertEqual(len(summaries), 1)
      self.assertEqual(summaries[0]["mean_percent"], 50.0)
      self.assertEqual(summaries[0]["training_seed_sd_percent"], 50.0)
      self.assertEqual(summaries[0]["environment_steps"], 2001 * 2048 * 24)
      # Two completed training seeds cannot masquerade as a three-seed result.
      (output / "full/seed44/iteration2000/parkour/parkour_student_manifest.json").unlink()
      with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
        main()
      self.assertEqual(json.loads((output / "curve_summary.json").read_text()), [])
      self.assertFalse((output / "initialization_curves.pdf").exists())
      # Cached results from a different evaluation protocol must be rejected.
      argv[-1] = "43"
      with patch("sys.argv", argv), redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "protocol mismatch"):
        main()


if __name__ == "__main__":
  unittest.main()
