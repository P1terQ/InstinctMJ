"""Plan/evaluate fixed checkpoints and plot independent-training-seed curves.

Input JSON: {"runs": [{"variant": "full", "seed": 42, "run_dir": "logs/..."}]}.
Only --execute launches evaluation; existing completed evaluations are reused.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import yaml

from instinct_mj.tasks.parkour.config.g1.agents.instinct_rl_hybrid_ablation_cfg import (
  HYBRID_ABLATION_TASKS,
  g1_parkour_hybrid_ablation_instinct_rl_cfg,
)


ROOT = Path(__file__).resolve().parents[4]


def _environment_contract(value: object) -> object:
  """GPU placement may differ while the physical training setup stays fixed."""
  if isinstance(value, dict):
    return {k: _environment_contract(v) for k, v in value.items() if k != "device"}
  if isinstance(value, list):
    return [_environment_contract(v) for v in value]
  return value


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--runs", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--iterations", type=int, nargs="+", default=[2000, 4000, 6000, 8000, 10000, 12000, 16000, 20000])
  parser.add_argument("--modes", nargs="+", choices=["parkour", "recovery", "rough", "push"], default=["parkour", "recovery"])
  parser.add_argument("--eval-seeds", type=int, nargs="+", default=[42, 43, 44])
  parser.add_argument("--repeats", type=int, default=8)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--execute", action="store_true")
  args = parser.parse_args()
  args.output = args.output.resolve()
  args.output.mkdir(parents=True, exist_ok=True)
  runs = json.loads(args.runs.read_text())["runs"]
  keys = [(r["variant"], r["seed"]) for r in runs]
  if len(set(keys)) != len(keys):
    parser.error("Each variant/training-seed pair must identify one run.")
  if args.repeats <= 0 or any(i <= 0 for i in args.iterations):
    parser.error("Iterations and repeats must be positive.")
  for values in (args.iterations, args.modes, args.eval_seeds):
    if len(values) != len(set(values)):
      parser.error("Iterations, modes, and reset seeds must be unique.")
  jobs, missing, observations, contracts = [], [], [], []
  ignored_algorithm_keys = {"transfer_blind_policy", "transfer_depth_encoder"}
  for run in runs:
    variant = run["variant"]
    if variant not in ("full", "plain_dual", "no_depth_transfer", "no_blind_transfer"):
      parser.error(f"Unknown variant: {variant}")
    path = Path(run["run_dir"])
    path = path if path.is_absolute() else ROOT / path
    agent_path = path / "params/agent.yaml"
    env_path = path / "params/env.yaml"
    if not agent_path.exists() or not env_path.exists():
      missing.append({"run": str(path), "reason": "training configs not present"})
      continue
    agent = yaml.safe_load(agent_path.read_text())
    env = yaml.load(env_path.read_text(), Loader=yaml.BaseLoader)
    expected = g1_parkour_hybrid_ablation_instinct_rl_cfg(variant).to_dict()
    if agent["seed"] != run["seed"]:
      raise ValueError(f"Training seed mismatch: {path}")
    if agent.get("resume", False):
      raise ValueError("Resumed-run interaction budgets require a separate interaction history; do not infer them from filenames.")
    if not agent["policy"].get("teacher_depth_encoder", False):
      raise ValueError(f"Expected teacher-encoder student architecture: {path}")
    for key, value in expected["algorithm"].items():
      if agent["algorithm"].get(key) != value:
        # YAML turns tuples into lists, so compare a normalized representation.
        if json.dumps(agent["algorithm"].get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
          raise ValueError(f"Algorithm setting {key} differs from pinned ablation: {path}")
    env_contract = dict(env)
    env_contract.pop("seed", None)
    contracts.append({
      "policy": agent["policy"], "normalizers": agent["normalizers"],
      "algorithm": {k: v for k, v in agent["algorithm"].items() if k not in ignored_algorithm_keys},
      "num_steps_per_env": agent["num_steps_per_env"], "env": _environment_contract(env_contract),
      "max_iterations": agent["max_iterations"],
    })
    if any(c != contracts[0] for c in contracts):
      raise ValueError("Unmatched training configuration: network/environment/optimization differs across runs.")
    num_envs = int(env["scene"]["num_envs"])
    for iteration in args.iterations:
      checkpoint = path / f"model_{iteration}.pt"
      if not checkpoint.exists():
        missing.append({"run": str(path), "iteration": iteration, "reason": "checkpoint absent"})
        continue
      for mode in args.modes:
        dest = args.output / variant / f"seed{run['seed']}" / f"iteration{iteration}" / mode
        command = [sys.executable, "-m", "instinct_mj.scripts.instinct_rl.benchmark_hybrid",
                   "--task", HYBRID_ABLATION_TASKS[variant], "--checkpoint", str(checkpoint),
                   "--output", str(dest), "--mode", mode, "--policy", "student",
                   "--seeds", *map(str, args.eval_seeds), "--repeats", str(args.repeats), "--device", args.device]
        # Standard runner saves periodic checkpoints before incrementing the
        # iteration counter; the final checkpoint is saved after incrementing.
        updates = iteration if iteration == agent["max_iterations"] else iteration + 1
        job = {"variant": variant, "training_seed": run["seed"], "iteration": iteration,
               "environment_steps": updates * num_envs * agent["num_steps_per_env"], "mode": mode, "command": command}
        jobs.append(job)
        manifest = dest / f"{mode}_student_manifest.json"
        episodes = dest / f"{mode}_student_episodes.csv"
        if not manifest.exists() and args.execute:
          subprocess.run(command, cwd=ROOT, check=True)
        print(shlex.join(command), flush=True)
        if not manifest.exists():
          continue
        saved = json.loads(manifest.read_text())
        expected_args = {"checkpoint": str(checkpoint), "task": HYBRID_ABLATION_TASKS[variant],
                         "policy": "student", "mode": mode, "seeds": args.eval_seeds, "repeats": args.repeats,
                         "terrain_seed": 20261028, "depth_mode": "normal", "yaw_deg": None, "parkour_push": 0.0}
        if any(saved["arguments"].get(k) != v for k, v in expected_args.items()):
          raise ValueError(f"Cached evaluation protocol mismatch: {dest}")
        if saved["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
          raise ValueError(f"Cached checkpoint mismatch: {dest}")
        with episodes.open() as stream:
          rows = list(csv.DictReader(stream))
        identities = {(int(r["seed"]), int(r["env_id"])) for r in rows}
        expected_identities = {(seed, i) for seed in args.eval_seeds for i in range(saved["num_envs"])}
        if len(identities) != len(rows) or identities != expected_identities:
          raise ValueError(f"Incomplete or duplicated evaluation episodes: {dest}")
        if mode == "parkour":
          successes = sum(r["route_success"] == "True" for r in rows)
        elif mode == "recovery":
          successes = sum(r["recovery_and_followup_success"] == "True" for r in rows)
        else:
          limit = 5.9 if mode == "rough" else 7.9
          successes = sum(r["fell"] == "False" and float(r["duration_s"]) >= limit for r in rows)
        observations.append({k: job[k] for k in ["variant", "training_seed", "iteration", "environment_steps", "mode"]}
                            | {"n": len(rows), "successes": successes, "success_rate": successes / len(rows)})
  (args.output / "evaluation_plan.json").write_text(json.dumps({"jobs": jobs, "missing": missing}, indent=2))
  if not observations:
    for name in ("per_training_seed.csv", "curve_summary.json", "initialization_curves.pdf", "initialization_curves.png"):
      (args.output / name).unlink(missing_ok=True)
    print("No completed evaluations. Plan saved; no curves or results fabricated.")
    return
  with (args.output / "per_training_seed.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(observations[0])); writer.writeheader(); writer.writerows(observations)
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, axes = plt.subplots(1, len(args.modes), figsize=(5 * len(args.modes), 3.6), squeeze=False)
  groups = []
  for ax, mode in zip(axes[0], args.modes):
    for variant in dict.fromkeys(r["variant"] for r in runs):
      xs, ys, stds = [], [], []
      for iteration in sorted(set(args.iterations)):
        values = [r for r in observations if (r["variant"], r["iteration"], r["mode"]) == (variant, iteration, mode)]
        # Partial training-seed cells remain in CSV but cannot form a publication curve.
        if len(values) != 3 or len({v["training_seed"] for v in values}) != 3:
          continue
        steps = {v["environment_steps"] for v in values}
        if len(steps) != 1:
          raise ValueError("Training interaction budgets do not match.")
        rates = [v["success_rate"] * 100 for v in values]
        xs.append(next(iter(steps))); ys.append(float(np.mean(rates))); stds.append(float(np.std(rates, ddof=1)))
        groups.append({"variant": variant, "iteration": iteration, "mode": mode, "environment_steps": xs[-1], "mean_percent": ys[-1], "training_seed_sd_percent": stds[-1]})
      if xs:
        ax.plot(xs, ys, "-o", label=variant)
        ax.fill_between(xs, np.maximum(0, np.array(ys)-stds), np.minimum(100, np.array(ys)+stds), alpha=.15)
    ax.set(xlabel="Total environment interactions", ylabel="Success (%)", title=mode, ylim=(0, 105))
    ax.grid(alpha=.2)
    if ax.get_legend_handles_labels()[0]: ax.legend()
  (args.output / "curve_summary.json").write_text(json.dumps(groups, indent=2))
  if groups:
    fig.tight_layout()
    for suffix in ["pdf", "png"]: fig.savefig(args.output / f"initialization_curves.{suffix}", dpi=180)
  else:
    for suffix in ["pdf", "png"]:
      (args.output / f"initialization_curves.{suffix}").unlink(missing_ok=True)
  plt.close(fig)


if __name__ == "__main__":
  main()
