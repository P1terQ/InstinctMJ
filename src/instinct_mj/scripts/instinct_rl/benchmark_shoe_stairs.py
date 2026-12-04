"""Fixed-condition staircase evaluation for the shoe AMP parkour teachers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml

import instinct_mj.tasks  # noqa: F401
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import load_env_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from instinct_mj.scripts.instinct_rl.play import _disable_headless_debug_visualization
from instinct_mj.rl.amp_runner import ContractAlignedAmpOnPolicyRunner


TASK = "Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0"
TERRAINS = ("pyramid_stairs", "pyramid_stairs_inv")


class StairBenchmarkEnv(InstinctRlEnv):
  """Save terminal state before the environment resets an episode."""

  def _reset_idx(self, env_ids) -> None:
    if getattr(self, "recording", False):
      ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
      ids = ids[self.active[ids]]
      if ids.numel():
        command = self.command_manager.get_term("base_velocity")
        terms_by_id = {}
        for index in ids.tolist():
          terms = [name for name in self.termination_manager.active_terms
                   if bool(self.termination_manager.get_term(name)[index])]
          fell = any(name in terms for name in
                     ("base_contact", "bad_orientation", "root_height", "nan_detection"))
          self.outcomes[index] = {
            "duration_s": float(self.episode_length_buf[index]) * self.step_dt,
            "termination": ";".join(terms),
            "fell": fell,
            "route_reached": bool(command.goal_success[index]),
            "success": bool(command.goal_success[index]) and not fell,
            "success_time_s": float(command.success_time[index]) if command.goal_success[index] else None,
            "progress_m": float(command.initial_goal_distance[index] - command.goal_distance[index]),
            "stall_steps": int(command.stall_steps[index]),
          }
        self.active[ids] = False
    super()._reset_idx(env_ids)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
  parser.add_argument("--repeats", type=int, default=16)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--task", default=TASK)
  parser.add_argument("--terrain-seed", type=int, default=20261109)
  args = parser.parse_args()
  configure_torch_backends()
  torch.set_num_threads(4)
  args.output.mkdir(parents=True, exist_ok=True)

  all_rows = []
  manifests = []
  for checkpoint in args.checkpoint:
    checkpoint = checkpoint.resolve()
    run_name = checkpoint.parent.name
    agent = yaml.safe_load((checkpoint.parent / "params/agent.yaml").read_text())
    cfg = load_env_cfg(args.task, play=False)
    cfg.seed = args.seeds[0]
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.monitors = {}
    cfg.episode_length_s = 20.0
    cfg.scene.num_envs = len(TERRAINS) * args.repeats
    _disable_headless_debug_visualization(cfg)

    generator = cfg.scene.terrain.terrain_generator
    generator.seed = args.terrain_seed
    generator.num_rows = 10
    generator.num_cols = len(TERRAINS)
    generator.sub_terrains = {
      name: sub for name, sub in generator.sub_terrains.items() if name in TERRAINS
    }
    for sub in generator.sub_terrains.values():
      sub.proportion = 1.0
    cfg.scene.terrain.max_init_terrain_level = generator.num_rows - 1
    cfg.scene.terrain.collision_debug_vis = False

    # Keep the physical task and AMP observation contract, but make resets and
    # commands deterministic enough for paired checkpoint comparisons.
    for name in ("physics_material", "random_camera_offsets", "push_robot",
                 "reset_from_recovery_motion", "setup_blind_amp_recovery"):
      cfg.events.pop(name, None)
    cfg.events["reset_robot_joints"].params = {
      "position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)
    }
    command_cfg = cfg.commands["base_velocity"]
    command_cfg.resampling_time_range = (1000.0, 1000.0)
    command_cfg.rel_standing_envs = 0.0
    command_cfg.random_velocity_terrain = []
    command_cfg.random_velocity_ranges = None
    command_cfg.velocity_ranges = {
      name: {"lin_vel_x": (0.6, 0.6), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)}
      for name in TERRAINS
    }
    command_cfg.ranges.lin_vel_x = (0.6, 0.6)
    command_cfg.ranges.lin_vel_y = (0.0, 0.0)
    command_cfg.ranges.ang_vel_z = (0.0, 0.0)

    env = StairBenchmarkEnv(cfg=cfg, device=args.device)
    vec = InstinctRlVecEnvWrapper(env)
    runner_cls = load_runner_cls(args.task) or ContractAlignedAmpOnPolicyRunner
    runner = runner_cls(vec, agent, log_dir=None, device=args.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=args.device)
    terrain = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    terrain_names = list(generator.sub_terrains)
    n = env.num_envs

    for seed in args.seeds:
      env.seed(seed)
      # One terrain column per direction, repeated across fixed difficulty rows.
      terrain.terrain_levels[:] = torch.arange(n, device=env.device) % 10
      terrain.terrain_types[:] = torch.arange(n, device=env.device) % 2
      terrain.env_origins[:] = terrain.terrain_origins[
        terrain.terrain_levels, terrain.terrain_types
      ]
      observations, _ = vec.reset()
      env.active = torch.ones(n, dtype=torch.bool, device=env.device)
      env.outcomes = {}
      env.recording = True
      start = time.monotonic()
      steps = round(cfg.episode_length_s / env.step_dt)
      with torch.no_grad():
        for step in range(steps + 1):
          actions = policy(observations)
          observations, _, _, _ = vec.step(actions)
          if step % 200 == 0:
            print(f"{run_name} seed={seed} step={step}/{steps} active={int(env.active.sum())}", flush=True)
          if not env.active.any():
            break
      if env.active.any():
        raise RuntimeError(f"Incomplete episodes for {run_name}, seed {seed}")
      for index in range(n):
        outcome = env.outcomes[index]
        all_rows.append({
          "checkpoint": str(checkpoint), "run": run_name, "seed": seed, "env_id": index,
          "terrain": terrain_names[index % 2],
          "terrain_row": int(index % 10), "command_vx": 0.6, **outcome,
        })
      print(f"COMPLETED {run_name} seed={seed} elapsed={time.monotonic()-start:.1f}s", flush=True)

    manifests.append({
      "checkpoint": str(checkpoint),
      "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "task": args.task, "terrain_seed": args.terrain_seed, "terrain_names": TERRAINS,
      "repeats": args.repeats, "seeds": args.seeds, "command_vx": 0.6,
      "protocol": "Deterministic paired staircase evaluation; frozen AMP policy; no PPO/update/teacher takeover; fixed terrain seed, zero joint reset randomization, no pushes/material/camera randomization; 20 s episodes.",
    })
    vec.close()

  csv_path = args.output / "stair_episodes.csv"
  with csv_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)

  summary = []
  for run in sorted({row["run"] for row in all_rows}):
    rows = [row for row in all_rows if row["run"] == run]
    for terrain_name in TERRAINS:
      subset = [row for row in rows if row["terrain"] == terrain_name]
      summary.append({
        "run": run, "terrain": terrain_name, "episodes": len(subset),
        "success_rate": float(np.mean([row["success"] for row in subset])),
        "route_reached_rate": float(np.mean([row["route_reached"] for row in subset])),
        "fall_rate": float(np.mean([row["fell"] for row in subset])),
        "mean_duration_s": float(np.mean([row["duration_s"] for row in subset])),
        "mean_success_time_s": float(np.mean([row["success_time_s"] for row in subset if row["success_time_s"] is not None])) if any(row["success_time_s"] is not None for row in subset) else None,
      })
  summary_path = args.output / "stair_summary.csv"
  with summary_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
  (args.output / "manifest.json").write_text(json.dumps({"runs": manifests, "summary": summary}, indent=2))
  print(f"SAVED {csv_path}")
  print(f"SAVED {summary_path}")
  for row in summary:
    print(row)


if __name__ == "__main__":
  main()
