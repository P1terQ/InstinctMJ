"""Print a matched multi-seed ablation plan; --execute runs it sequentially."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from instinct_mj.tasks.parkour.config.g1.agents.instinct_rl_hybrid_ablation_cfg import HYBRID_ABLATION_TASKS


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--variants", nargs="+", choices=HYBRID_ABLATION_TASKS, default=[
    "full", "plain_dual", "no_depth_transfer", "no_blind_transfer",
  ])
  parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--max-iterations", type=int, default=20000)
  parser.add_argument("--manifest", type=Path)
  parser.add_argument("--execute", action="store_true")
  args = parser.parse_args()
  if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
    parser.error("Seeds and variants must be unique.")
  if args.num_envs <= 0 or args.max_iterations <= 0:
    parser.error("Environment count and iteration budget must be positive.")
  jobs = []
  for variant in args.variants:
    for seed in args.seeds:
      command = [
        sys.executable, "-m", "instinct_mj.scripts.instinct_rl.train", HYBRID_ABLATION_TASKS[variant],
        "--device", args.device, "--num-envs", str(args.num_envs),
        "--agent.seed", str(seed), "--agent.run_name", f"{variant}_seed{seed}",
        "--agent.max_iterations", str(args.max_iterations),
      ]
      jobs.append({"variant": variant, "training_seed": seed, "command": command})
  if args.manifest:
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"status": "planned", "jobs": jobs}, indent=2) + "\n")
  root = Path(__file__).resolve().parents[4]
  for job in jobs:
    print(shlex.join(job["command"]), flush=True)
    if args.execute:
      subprocess.run(job["command"], cwd=root, check=True)


if __name__ == "__main__":
  main()
