"""Paired first-episode comparisons of hybrid student and its frozen teachers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from mjlab.managers import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import resolve_matching_names_values
from mjlab.utils.torch import configure_torch_backends

import instinct_mj.tasks  # noqa: F401
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import load_env_cfg, load_runner_cls
from instinct_mj.scripts.instinct_rl.play import _disable_headless_debug_visualization

TASK = "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0"
TERRAINS = ("square_gaps", "pyramid_stairs", "pyramid_stairs_high", "pyramid_stairs_inv",
            "pyramid_stairs_inv_high", "boxes", "hf_pyramid_slope_inv")
COMMANDS = [(0., 0., 0.), (0.5, 0., 0.), (1.2, 0., 0.), (1.8, 0., 0.),
            (2.4, 0., 0.), (3., 0., 0.), (-0.3, 0., 0.), (-0.6, 0., 0.),
            (-1., 0., 0.), (-1.5, 0., 0.), (0., 0.5, 0.), (0., -0.5, 0.),
            (0., 1., 0.), (0., -1., 0.), (0., 0., 0.8), (0., 0., -0.8),
            (0., 0., 1.57), (0., 0., -1.57), (1., 0.5, 0.6), (1., -0.5, -0.6)]


def recovery_reset(env, env_ids: torch.Tensor) -> None:
  """Use only non-standing dataset frames, with exactly paired reset states."""
  path = Path(__file__).resolve().parents[4] / "assets/motions/g1/blind_amp/Recovery/fallAndGetUp1_subject1_retargeted.npz"
  if not hasattr(env, "benchmark_motion"):
    with np.load(path) as raw:
      env.benchmark_motion = {k: torch.as_tensor(raw[k], device=env.device) for k in
        ("base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w", "joint_pos", "joint_vel")}
    m = env.benchmark_motion
    g = torch.tensor([0., 0., -1.], device=env.device).expand(m["base_quat_w"].shape[0], -1)
    upright = -quat_apply_inverse(m["base_quat_w"], g)[:, 2]
    env.benchmark_fallen_frames = torch.where((upright < 0.5) & (m["base_pos_w"][:, 2] < 0.5))[0]
    if env.benchmark_fallen_frames.numel() == 0:
      raise RuntimeError("No fallen recovery frames")
  pool = env.benchmark_fallen_frames
  ids = pool[torch.randint(pool.numel(), (env_ids.numel(),), device=env.device)]
  env.benchmark_frame_ids[env_ids] = ids
  m = env.benchmark_motion
  robot = env.scene["robot"]
  pos = m["base_pos_w"][ids].clone()
  pos[:, :2] = env.scene.env_origins[env_ids, :2]
  pos[:, 2] += env.scene.env_origins[env_ids, 2]
  robot.write_root_link_pose_to_sim(torch.cat((pos, m["base_quat_w"][ids]), -1), env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(torch.cat((m["base_lin_vel_w"][ids], m["base_ang_vel_w"][ids]), -1), env_ids=env_ids)
  limits = robot.data.soft_joint_pos_limits[env_ids]
  robot.write_joint_state_to_sim(m["joint_pos"][ids].clamp(limits[..., 0], limits[..., 1]),
                                m["joint_vel"][ids], env_ids=env_ids)


class BenchmarkEnv(InstinctRlEnv):
  """Capture terminal route state before automatic reset clears it."""

  def _reset_idx(self, env_ids) -> None:
    if getattr(self, "recording", False):
      ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
      ids = ids[self.active[ids]]
      if ids.numel():
        command = self.command_manager.get_term("base_velocity")
        for index in ids.tolist():
          terms = [name for name in self.termination_manager.active_terms
                   if bool(self.termination_manager.get_term(name)[index])]
          fell = any(x in terms for x in ("base_contact", "bad_orientation", "root_height", "gap_ankle_below_ground", "nan_detection"))
          self.outcomes[index] = {"duration_s": float(self.episode_length_buf[index]) * self.step_dt,
            "termination": ";".join(terms), "fell": fell,
            "route_reached": bool(command.goal_success[index]),
            "route_success": bool(command.goal_success[index]) and not fell,
            "success_time_s": float(command.success_time[index]) if command.goal_success[index] else None,
            "progress_m": float(command.initial_goal_distance[index] - command.goal_distance[index]),
            "stall_steps": int(command.stall_steps[index])}
        self.active[ids] = False
    super()._reset_idx(env_ids)


def main() -> None:
  parser = argparse.ArgumentParser(__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--mode", choices=("parkour", "rough", "push", "recovery"), required=True)
  parser.add_argument("--policy", choices=("student", "blind", "depth"), required=True)
  parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
  parser.add_argument("--repeats", type=int, default=8)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--depth-mode", choices=("normal", "zero", "shuffle"), default="normal")
  parser.add_argument("--task", default=TASK)
  parser.add_argument("--terrain-seed", type=int, default=20261028)
  parser.add_argument("--yaw-deg", type=float, default=None)
  parser.add_argument("--parkour-push", type=float, default=0.)
  args = parser.parse_args()
  torch.set_num_threads(4)
  configure_torch_backends()
  args.output.mkdir(parents=True, exist_ok=True)
  cfg = load_env_cfg(args.task, play=False)
  agent = yaml.safe_load((args.checkpoint.parent / "params/agent.yaml").read_text())
  saved_student_env = yaml.load((args.checkpoint.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
  cfg.actions["joint_pos"].scale = {
    k: float(v) for k, v in saved_student_env["actions"]["joint_pos"]["scale"].items()
  }
  cfg.seed = args.seeds[0]
  cfg.curriculum = {}
  cfg.rewards = {"is_alive": cfg.rewards["is_alive"]}
  cfg.metrics = {}
  cfg.monitors = {}
  for group in cfg.observations.values():
    group.enable_corruption = False
  cfg.observations = {k: v for k, v in cfg.observations.items() if k in ("policy", "critic")}
  for name in ("physics_material", "random_camera_offsets", "push_robot", "reset_from_recovery_motion", "setup_blind_amp_recovery"):
    cfg.events.pop(name, None)
  cfg.events["reset_robot_joints"].params = {"position_range": (0., 0.), "velocity_range": (0., 0.)}
  if args.yaw_deg is not None:
    angle = float(np.deg2rad(args.yaw_deg))
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (angle, angle)
  # Fixed nominal dynamics; camera processing/noise is retained and seeded.
  _disable_headless_debug_visualization(cfg)
  gen = cfg.scene.terrain.terrain_generator
  gen.seed = args.terrain_seed
  gen.num_rows = 10 if args.mode == "parkour" else 3
  gen.num_cols = 7 if args.mode == "parkour" else 1
  gen.sub_terrains = {k: v for k, v in gen.sub_terrains.items() if k in (TERRAINS if args.mode == "parkour" else ("perlin_rough",))}
  for sub in gen.sub_terrains.values():
    sub.proportion = 1.
  if args.mode in ("rough", "recovery"):
    gen.size = (40., 40.)
    gen.sub_terrains["perlin_rough"].size = (40., 40.)
  cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1
  cfg.scene.terrain.collision_debug_vis = False
  command_cfg = cfg.commands["base_velocity"]
  command_cfg.velocity_ranges = {k: v for k, v in command_cfg.velocity_ranges.items() if k in gen.sub_terrains}
  command_cfg.random_velocity_terrain = [] if args.mode == "parkour" else ["perlin_rough"]
  command_cfg.random_velocity_ranges = None
  command_cfg.turning_velocity_terrain = None
  command_cfg.rel_standing_envs = 0.
  command_cfg.random_velocity_rel_standing_envs = 0.
  command_cfg.resampling_time_range = (1000., 1000.)
  command_cfg.random_velocity_resampling_time_range = None
  command_cfg.random_lin_vel_deadband = 0.
  command_cfg.random_ang_vel_deadband = 0.
  cfg.episode_length_s = {"parkour": 20., "rough": 6., "push": 8., "recovery": 12.}[args.mode]
  if args.mode != "parkour":
    cfg.terminations.pop("gap_ankle_below_ground", None)
  cfg.scene.num_envs = args.repeats * {"parkour": 28, "rough": len(COMMANDS), "push": 12, "recovery": 12}[args.mode]
  if args.mode == "recovery":
    cfg.events["recovery_reset"] = EventTermCfg(func=recovery_reset, mode="reset")
    # Full 12-second trial, since standard fallen-state terminations would
    # immediately kill recovery. Numerical failures still terminate.
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "nan_detection")}
  # The runner is used only to restore frozen policies/normalizers. No act(),
  # PPO, DAgger routing, or curriculum update is called during evaluation.
  agent["num_steps_per_env"] = 1
  env = BenchmarkEnv(cfg=cfg, device=args.device)
  env.benchmark_frame_ids = torch.full((env.num_envs,), -1, device=env.device)
  vec = InstinctRlVecEnvWrapper(env)
  runner = load_runner_cls(args.task)(vec, agent, log_dir=None, device=args.device)
  runner.load(str(args.checkpoint))
  student = runner.get_inference_policy(device=args.device)
  segments = vec.get_obs_format()["policy"]
  depth_start = 0
  for name, shape in segments.items():
    if name == "depth_image":
      break
    depth_start += int(np.prod(shape))
  depth_slice = slice(depth_start, depth_start + int(np.prod(segments["depth_image"])))
  command = env.command_manager.get_term("base_velocity")
  robot = env.scene["robot"]
  action_term = env.action_manager.get_term("joint_pos")
  if args.policy != "student":
    # Restore the runner under the student's contract first. Execute each
    # teacher directly with its own normalization and native action units.
    teacher_checkpoint = Path(agent["algorithm"][f"{args.policy}_teacher_checkpoint"])
    if not teacher_checkpoint.is_absolute():
      teacher_checkpoint = Path(__file__).resolve().parents[4] / teacher_checkpoint
    teacher_env = yaml.load((teacher_checkpoint.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    teacher_action = teacher_env["actions"]["joint_pos"]
    teacher_joints = teacher_env["scene"]["entities"]["robot"]["init_state"]["joint_pos"]
    assert teacher_action["use_default_offset"] == "true" and teacher_action["clip"] == "null"
    assert teacher_action["actuator_names"] == list(action_term.cfg.actuator_names)
    for name, mapping, default in (("scale", teacher_action["scale"], 1.), ("offset", teacher_joints, 0.)):
      ids, _, values = resolve_matching_names_values({k: float(v) for k, v in mapping.items()}, action_term.target_names)
      value = torch.full((env.num_envs, vec.num_actions), default, device=env.device)
      value[:, ids] = torch.tensor(values, device=env.device)
      setattr(action_term, f"_{name}", value)
  pelvis = robot.body_names.index("pelvis")
  terrain = env.scene.terrain
  n = env.num_envs
  device = env.device
  all_rows = []
  for seed in args.seeds:
    env.recording = False
    env.seed(seed)
    # Difficulty rows and conditions stay fixed, not adapted to policy success.
    levels = torch.tensor([1, 4, 7, 9] if args.mode == "parkour" else [0, 1, 2], device=device)
    row_index = torch.arange(n, device=device)
    if args.mode == "parkour":
      row_index = row_index // args.repeats
    else:
      row_index = row_index % args.repeats
    terrain.terrain_levels[:] = levels[row_index % len(levels)]
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    obs, _ = vec.reset()
    env.active = torch.ones(n, dtype=torch.bool, device=device)
    env.outcomes = {}
    commands = torch.tensor(COMMANDS, device=device)[torch.arange(n, device=device) // args.repeats] if args.mode == "rough" else torch.zeros(n, 3, device=device)
    if args.mode == "push":
      commands[:, 0] = 0.6
    # Conditions: 4 world-axis directions x 3 planar delta-v magnitudes.
    push_case = torch.arange(n, device=device) // args.repeats
    magnitude = torch.tensor([0.5, 1., 1.5], device=device)[push_case % 3]
    direction = push_case // 3
    if args.mode == "parkour" and args.parkour_push > 0.:
      magnitude = torch.full((n,), args.parkour_push, device=device)
      direction = torch.arange(n, device=device) % 4
    delta = torch.zeros(n, 6, device=device)
    delta[:, 0] = torch.where(direction == 0, magnitude, torch.where(direction == 1, -magnitude, 0.))
    delta[:, 1] = torch.where(direction == 2, magnitude, torch.where(direction == 3, -magnitude, 0.))
    if args.mode != "parkour":
      command.random_lin_vel_x[:] = commands[:, 0]
      command.random_lin_vel_y[:] = commands[:, 1]
      command.random_ang_vel_z[:] = commands[:, 2]
      command._update_command()
      obs, _ = vec.get_observations()
    initial = {"qpos": robot.data.joint_pos.cpu().numpy().copy(),
      "root_pos": robot.data.root_link_pos_w.cpu().numpy().copy(),
      "root_quat": robot.data.root_link_quat_w.cpu().numpy().copy(),
      "root_vel": robot.data.root_link_lin_vel_w.cpu().numpy().copy(),
      "joint_vel": robot.data.joint_vel.cpu().numpy().copy(),
      "goal": command.pos_command_w.cpu().numpy().copy(),
      "max_command": command.max_command_b.cpu().numpy().copy(),
      "levels": terrain.terrain_levels.cpu().numpy().copy(),
      "terrain_types": terrain.terrain_types.cpu().numpy().copy(),
      "command": commands.cpu().numpy(), "recovery_frame": env.benchmark_frame_ids.cpu().numpy().copy()}
    np.savez_compressed(args.output / f"{args.mode}_{args.policy}_seed{seed}_initial.npz", **initial)
    initial_distance = command.initial_goal_distance.cpu().numpy().copy()
    sums = torch.zeros(n, 6, device=device)
    counts = torch.zeros(n, device=device)
    hold = torch.zeros(n, dtype=torch.long, device=device)
    recovered_at = torch.full((n,), -1., device=device)
    follow_count = torch.zeros(n, device=device)
    follow_error = torch.zeros(n, device=device)
    follow_upright = torch.zeros(n, device=device)
    post_push_hold = torch.zeros(n, dtype=torch.long, device=device)
    push_recovered = torch.zeros(n, dtype=torch.bool, device=device)
    env.recording = True
    start = time.monotonic()
    steps = round(cfg.episode_length_s / env.step_dt)
    for step in range(steps + 1):
      with torch.no_grad():
        if args.mode == "recovery":
          commands[:, 0] = torch.where(recovered_at >= 0., 0.5, 0.)
        if args.mode != "parkour":
          command.random_lin_vel_x[:] = commands[:, 0]
          command.random_lin_vel_y[:] = commands[:, 1]
          command.random_ang_vel_z[:] = commands[:, 2]
          command._update_command()
          # Recompute without advancing history, matching the current command.
          obs, _ = vec.get_observations()
        gravity = quat_apply_inverse(robot.data.body_link_quat_w[:, pelvis], robot.data.gravity_vec_w)
        height = robot.data.body_link_pos_w[:, pelvis, 2] - terrain.env_origins[:, 2]
        vel = robot.data.root_link_lin_vel_b
        yaw = robot.data.root_link_ang_vel_b[:, 2]
        error = torch.stack((vel[:, 0] - commands[:, 0], vel[:, 1] - commands[:, 1], yaw - commands[:, 2]), -1)
        active = env.active
        if step >= 50:
          sums[active, :3] += error[active].abs()
          sums[active, 3:] += error[active].square()
          counts[active] += 1
        stable = (-gravity[:, 2] > 0.9) & (height > 0.65) & (height < 1.1) & (robot.data.root_link_lin_vel_w.norm(dim=-1) < 0.5)
        if args.mode == "recovery":
          hold[:] = torch.where(stable & active, hold + 1, 0)
          newly = (hold >= 25) & (recovered_at < 0.)
          recovered_at[newly] = step * env.step_dt
          follow = (recovered_at >= 0.) & (step * env.step_dt >= recovered_at + 1.) & active
          follow_count[follow] += 1
          follow_error[follow] += error[follow, :2].norm(dim=-1)
          follow_upright[follow] += ((-gravity[follow, 2] > 0.9) & (height[follow] > 0.65)).float()
        if args.mode == "push" or (args.mode == "parkour" and args.parkour_push > 0.):
          if step == 100:
            push = delta * active.unsqueeze(-1)
            robot.write_root_link_velocity_to_sim(torch.cat((robot.data.root_link_lin_vel_w, robot.data.root_link_ang_vel_w), -1) + push)
            env.sim.forward()
          good = (-gravity[:, 2] > 0.9) & (height > 0.65) & (error[:, :2].norm(dim=-1) < 0.3) & (error[:, 2].abs() < 0.4)
          post_push_hold[:] = torch.where(good & active & (step > 100), post_push_hold + 1, 0)
          push_recovered |= post_push_hold >= 25
        if args.policy == "student":
          policy_obs = obs
          if args.depth_mode != "normal":
            policy_obs = obs.clone()
            if args.depth_mode == "zero":
              policy_obs[:, depth_slice] = 0.
            else:
              # Exchange complete depth histories across environments while
              # retaining their internal time ordering and value distribution.
              policy_obs[:, depth_slice] = obs[:, depth_slice].roll(37, dims=0)
          action = student(policy_obs)
        else:
          teacher_obs = runner.alg._blind_observation(obs) if args.policy == "blind" else obs
          teacher_norm = getattr(runner.alg, f"{args.policy}_normalizer")
          if teacher_norm is not None:
            teacher_obs = teacher_norm(teacher_obs)
          action = getattr(runner.alg, f"{args.policy}_teacher").act_inference(teacher_obs)
        if not torch.isfinite(action).all():
          raise RuntimeError("Nonfinite policy output")
        obs, _, _, _ = vec.step(action)
      if step % 100 == 0:
        print(f"PROGRESS {args.mode} {args.policy} seed={seed} step={step}/{steps} active={int(env.active.sum())} elapsed={time.monotonic()-start:.1f}s", flush=True)
      if not env.active.any():
        break
    if env.active.any():
      raise RuntimeError("Incomplete first episodes")
    for i in range(n):
      outcome = env.outcomes[i]
      count = float(counts[i])
      row = {"policy": args.policy, "mode": args.mode, "seed": seed, "env_id": i,
        "terrain": TERRAINS[int(terrain.terrain_types[i])] if args.mode == "parkour" else "perlin_rough",
        "terrain_row": int(initial["levels"][i]), "initial_goal_distance_m": float(initial_distance[i]),
        "command_vx": float(initial["command"][i, 0]), "command_vy": float(initial["command"][i, 1]),
        "command_yaw": float(initial["command"][i, 2]), **outcome,
        "tracking_samples": int(count), "recovered": bool(recovered_at[i] >= 0.),
        "recovery_time_s": float(recovered_at[i]) if recovered_at[i] >= 0. else None,
        "followup_samples": int(follow_count[i]),
        "followup_xy_mae": float(follow_error[i] / follow_count[i]) if follow_count[i] else None,
        "followup_upright_fraction": float(follow_upright[i] / follow_count[i]) if follow_count[i] else None,
        "push_direction": ["+x", "-x", "+y", "-y"][int(direction[i])] if args.mode == "push" or args.parkour_push > 0. else None,
        "push_delta_v_mps": float(magnitude[i]) if args.mode == "push" or args.parkour_push > 0. else None,
        "push_recovered": bool(push_recovered[i]) if args.mode == "push" else None}
      for j, name in enumerate(("vx", "vy", "yaw")):
        row[name + "_mae"] = float(sums[i, j] / count) if count else None
        row[name + "_rmse"] = float((sums[i, j+3] / count).sqrt()) if count else None
      row["recovery_and_followup_success"] = row["recovered"] and not row["fell"] and row["followup_samples"] >= 100 and row["followup_xy_mae"] < 0.3 and row["followup_upright_fraction"] >= 0.95
      all_rows.append(row)
    path = args.output / f"{args.mode}_{args.policy}_episodes.csv"
    with path.open("w") as f:
      writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
      writer.writeheader(); writer.writerows(all_rows)
    print(f"SAVED {path} rows={len(all_rows)}", flush=True)
  manifest = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "blind_teacher": agent["algorithm"]["blind_teacher_checkpoint"],
    "depth_teacher": agent["algorithm"]["depth_teacher_checkpoint"],
    "num_envs": n, "episode_length_s": cfg.episode_length_s,
    "terrain_seed": gen.seed, "terrain_rows": gen.num_rows, "terrain_size": gen.size,
    "observation_format": vec.get_obs_format(), "action_scale": torch.as_tensor(action_term.scale).cpu().tolist(),
    "protocol": "First episode only; no teacher intervention, no updates; disabled observation corruption, material/camera-extrinsic randomization and random pushes; retained camera processing/noise; all configured non-recovery terminations retained."}
  (args.output / f"{args.mode}_{args.policy}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
  vec.close()


if __name__ == "__main__":
  main()
