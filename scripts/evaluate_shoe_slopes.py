"""Diagnose slope targets and traversal using the existing play policy loader."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg

import instinct_mj.scripts.instinct_rl.play as play


def main() -> None:
  parser = argparse.ArgumentParser(__doc__)
  parser.add_argument('--checkpoint', required=True)
  parser.add_argument('--angle', type=float, required=True)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--steps', type=int, default=500)
  args = parser.parse_args()
  original_load = play.load_env_cfg
  original_rollout = play._run_headless_rollout
  results: dict[str, Any] = {
    'angle_deg': args.angle, 'checkpoint': args.checkpoint, 'phases': {},
    'seed': 42, 'num_envs': 6, 'steps_per_phase': args.steps, 'step_dt_s': 0.02,
  }
  reward_terms: dict[str, RewardTermCfg] = {}

  def load(task_name: str, **kwargs: Any) -> ManagerBasedRlEnvCfg:
    cfg = original_load(task_name, **kwargs)
    cfg.seed = 42
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {
      name: terrain for name, terrain in generator.sub_terrains.items()
      if name in ('hf_pyramid_slope', 'hf_pyramid_slope_inv')
    }
    for terrain in generator.sub_terrains.values():
      terrain.proportion = 0.5
      terrain.slope_range = (math.tan(math.radians(args.angle)),) * 2
    generator.num_rows = 3
    generator.num_cols = 2
    cfg.scene.terrain.max_init_terrain_level = 2
    cfg.curriculum = {}
    for term in cfg.rewards.values():
      if term is None:
        continue
      if 'curriculum_terrain_names' in term.params:
        term.params['curriculum_terrain_names'] = ()
      if 'terrain_weight_scales' in term.params:
        term.params['terrain_weight_scales'] = {}
    cfg.commands['base_velocity'].velocity_ranges = {
      name: limits for name, limits in cfg.commands['base_velocity'].velocity_ranges.items()
      if name in generator.sub_terrains
    }
    cfg.commands['base_velocity'].random_velocity_terrain = []
    cfg.commands['base_velocity'].rel_standing_envs = 0.0
    cfg.commands['base_velocity'].resampling_time_range = (100., 100.)
    cfg.episode_length_s = args.steps * 0.02 + 1.0
    reward_terms.update(cfg.rewards)
    return cfg

  def rollout(
    env: play._ViewerEnvAdapter, policy: Callable[[Any], torch.Tensor], **_kwargs: Any,
  ) -> None:
    unwrapped = env.unwrapped
    command = unwrapped.command_manager.get_term('base_velocity')
    command.terrain_name_indices['square_gaps'] = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device,
    )
    robot = unwrapped.scene['robot']
    reward_terms['feet_flat_ori'].params['asset_cfg'].resolve(unwrapped.scene)
    names = ('hf_pyramid_slope', 'hf_pyramid_slope_inv')
    results['target_patches'] = {}
    for name in names:
      index = list(unwrapped.scene.terrain.cfg.terrain_generator.sub_terrains).index(name)
      points = command.valid_targets[:, index]
      origins = unwrapped.scene.terrain.terrain_origins[:, index].unsqueeze(1)
      offsets = points - origins
      results['target_patches'][name] = {
        'count': int(offsets.numel() // 3),
        'fraction_within_5cm_of_spawn_ground_height': float((offsets[..., 2].abs() < 0.05).float().mean()),
        'mean_xy_radius_m': float(offsets[..., :2].norm(dim=-1).mean()),
      }
    for phase in ('sampled_targets', 'forced_forward_target'):
      obs, _ = env.reset()
      command.is_standing_env[:] = False
      start = robot.data.root_link_pos_w.clone()
      if phase == 'forced_forward_target':
        command.pos_command_w[:] = unwrapped.scene.terrain.env_origins
        command.pos_command_w[:, 0] += 3.0
        command.max_command_b[:, 0] = 0.6
        command._update_command()
        obs = env.get_observations()
      target_offset = (command.pos_command_w - start).clone()
      target = command.pos_command_w.clone()
      min_goal_distance = target_offset[:, :2].norm(dim=-1)
      alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
      maximum_x = torch.zeros(env.num_envs, device=env.device)
      maximum_radius = torch.zeros_like(maximum_x)
      height_change = torch.zeros_like(maximum_x)
      command_sum = torch.zeros_like(maximum_x)
      velocity_sum = torch.zeros_like(maximum_x)
      count = torch.zeros_like(maximum_x)
      feet_cost = torch.zeros_like(maximum_x)
      surface_feet_cost = torch.zeros_like(maximum_x)
      term = reward_terms['feet_flat_ori']
      original_params = {
        key: value for key, value in term.params.items()
        if key not in ('surface_normal_terrain_names', 'height_sensor_names', 'command_name')
      }
      for step in range(args.steps):
        with torch.no_grad():
          delta = robot.data.root_link_pos_w - start
          distance = (robot.data.root_link_pos_w[:, :2] - target[:, :2]).norm(dim=-1)
          min_goal_distance = torch.minimum(min_goal_distance, torch.where(alive, distance, torch.inf))
          maximum_x = torch.maximum(maximum_x, torch.where(alive, delta[:, 0], 0.))
          maximum_radius = torch.maximum(maximum_radius, torch.where(alive, delta[:, :2].norm(dim=-1), 0.))
          height_change = torch.where(alive & (delta[:, 2].abs() > height_change.abs()), delta[:, 2], height_change)
          command_sum += alive * command.vel_command_b[:, :2].norm(dim=-1)
          velocity_sum += alive * robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
          feet_cost += alive * term.func(unwrapped, **original_params) * term.weight
          surface_feet_cost += alive * term.func(unwrapped, **term.params) * term.weight
          count += alive
          obs, _, dones, _ = env.step(policy(obs))
          alive &= ~dones.bool()
        if (step + 1) % 100 == 0:
          print(f'{phase}: {step + 1}/{args.steps} steps', flush=True)
      phase_results = {}
      for name in names:
        mask = command.terrain_name_indices[name]
        phase_results[name] = {
          'env_count': int(mask.sum()),
          'min_goal_distance_m': min_goal_distance[mask].cpu().tolist(),
          'target_offsets_xyz_m': target_offset[mask].cpu().tolist(),
          'max_forward_m': maximum_x[mask].cpu().tolist(),
          'max_xy_displacement_m': maximum_radius[mask].cpu().tolist(),
          'signed_max_height_change_m': height_change[mask].cpu().tolist(),
          'survived_without_reset': alive[mask].cpu().tolist(),
          'mean_command_speed_mps': (command_sum / count.clamp(min=1))[mask].cpu().tolist(),
          'mean_actual_xy_speed_mps': (velocity_sum / count.clamp(min=1))[mask].cpu().tolist(),
          'mean_feet_flat_reward_per_s': (feet_cost / count.clamp(min=1))[mask].cpu().tolist(),
          'mean_surface_feet_reward_per_s': (surface_feet_cost / count.clamp(min=1))[mask].cpu().tolist(),
        }
      results['phases'][phase] = phase_results
      print(phase, json.dumps(phase_results), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')

  play.load_env_cfg = load
  play._run_headless_rollout = rollout
  try:
    play.run_play('Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0', play.PlayConfig(
      checkpoint_file=args.checkpoint, viewer='none', device='cuda:0', num_envs=6,
    ))
  finally:
    play.load_env_cfg = original_load
    play._run_headless_rollout = original_rollout


if __name__ == '__main__':
  main()
