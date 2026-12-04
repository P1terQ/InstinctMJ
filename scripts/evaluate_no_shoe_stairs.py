"""Compare frozen no-shoe policies on the same ordinary stair geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp

import instinct_mj.scripts.instinct_rl.play as play


def main() -> None:
  parser = argparse.ArgumentParser(__doc__)
  parser.add_argument('--checkpoint', required=True)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--steps', type=int, default=500)
  parser.add_argument('--tread', type=float, default=0.30)
  parser.add_argument('--height', type=float, default=0.14)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--measure-contacts', action='store_true')
  args = parser.parse_args()
  if min(args.steps, args.tread, args.height) <= 0:
    parser.error('steps, tread and height must be positive')
  original_load = play.load_env_cfg
  original_rollout = play._run_headless_rollout
  terms: dict[str, Any] = {}

  def load(task_name: str, **kwargs: Any) -> Any:
    cfg = original_load(task_name, **kwargs)
    cfg.seed = args.seed
    generator = cfg.scene.terrain.terrain_generator
    generator.sub_terrains = {
      name: terrain for name, terrain in generator.sub_terrains.items()
      if name in ('pyramid_stairs', 'pyramid_stairs_inv')
    }
    for terrain in generator.sub_terrains.values():
      terrain.proportion = 0.5
      terrain.step_width = args.tread
      terrain.step_height_range = (args.height, args.height)
    generator.num_rows = 3
    generator.num_cols = 2
    cfg.scene.terrain.max_init_terrain_level = 2
    cfg.curriculum = {}
    cfg.episode_length_s = args.steps * 0.02 + 1.0
    command = cfg.commands['base_velocity']
    command.velocity_ranges = {k: v for k, v in command.velocity_ranges.items() if k in generator.sub_terrains}
    command.random_velocity_terrain = []
    command.turning_velocity_terrain = []
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (100.0, 100.0)
    # Frozen actions do not depend on reward. Compute diagnostics explicitly,
    # at full strength with the same definitions for all checkpoints.
    terms.update(cfg.rewards)
    cfg.rewards = {'is_alive': cfg.rewards['is_alive']}
    cfg.terminations.pop('gap_ankle_below_ground', None)
    return cfg

  def rollout(env: Any, policy: Any, **kwargs: Any) -> None:
    raw = env.unwrapped
    command = raw.command_manager.get_term('base_velocity')
    robot = raw.scene['robot']
    for term in terms.values():
      if term is not None:
        for value in term.params.values():
          if hasattr(value, 'resolve'):
            value.resolve(raw.scene)
    obs, _ = env.reset()
    start = robot.data.root_link_pos_w.clone()
    command.pos_command_w[:] = raw.scene.terrain.env_origins
    command.pos_command_w[:, 0] += 3.7
    command.max_command_b[:, 0] = 0.6
    command._update_command()
    obs = env.get_observations()
    target = command.pos_command_w[:, :2].clone()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    maximum_x = torch.zeros(env.num_envs, device=env.device)
    minimum_distance = (target - start[:, :2]).norm(dim=-1)
    counts = torch.zeros_like(maximum_x)
    costs = {k: torch.zeros_like(maximum_x) for k in ('foot_stumble', 'feet_near_edge', 'volume_points_penetration', 'swing_min_clearance')}
    contact_counts = torch.zeros(env.num_envs, 2, device=env.device)
    last_foot = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    last_height = torch.full_like(maximum_x, torch.nan)
    same_height_events = torch.zeros_like(maximum_x)
    adjacent_height_events = torch.zeros_like(maximum_x)
    terminations = {k: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                    for k in raw.termination_manager.active_terms}
    if args.measure_contacts:
      model = raw.sim.mj_model
      data = raw.sim.wp_data
      bodies = [model.body(i).name.rsplit('/', 1)[-1] for i in range(model.nbody)]
      geom_bodies = np.asarray(model.geom_bodyid)
      foot_by_geom = np.full(model.ngeom, -1)
      for foot, body_name in enumerate(('left_ankle_roll_link', 'right_ankle_roll_link')):
        foot_by_geom[geom_bodies == bodies.index(body_name)] = foot
      terrain_box = (geom_bodies == bodies.index('terrain')) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
      tread_box = terrain_box & np.isclose(2 * model.geom_size[:, 0], args.tread, atol=1e-5)
      if not tread_box.any():
        raise RuntimeError('No stair boxes with the requested tread width')
      contact_arrays = {
        name: wp.to_torch(getattr(data.contact, name))
        for name in ('geom', 'worldid', 'pos', 'frame', 'dist')
      }
      nacon = wp.to_torch(data.nacon)
      geom_pos = wp.to_torch(data.geom_xpos)[0].cpu().numpy().copy()
      track = [
        {'tread_contacts': [], 'riser_contact_starts': [], 'riser_contact_foot_frames': 0,
         'stumble_frames': 0, 'stumble_with_riser_frames': 0, 'valid_frames': 0}
        for _ in range(env.num_envs)
      ]
      active_tread = np.full((env.num_envs, 2), -1)
      candidate_tread = active_tread.copy()
      previous_riser = np.zeros((env.num_envs, 2), dtype=bool)
      candidate_edge_distance = np.zeros((env.num_envs, 2))
      candidate_frame = np.zeros((env.num_envs, 2), dtype=int)
    for step in range(args.steps):
      with torch.no_grad():
        delta = robot.data.root_link_pos_w[:, 0] - start[:, 0]
        maximum_x = torch.maximum(maximum_x, torch.where(alive, delta, 0.0))
        distance = (robot.data.root_link_pos_w[:, :2] - target).norm(dim=-1)
        minimum_distance = torch.minimum(minimum_distance, torch.where(alive, distance, torch.inf))
        for name in costs:
          term = terms[name]
          params = dict(term.params)
          for key in ('curriculum_start_step', 'curriculum_end_step'):
            if key in params:
              params[key] = 0
          params.pop('terrain_weight_scales', None)
          value = term.func(raw, **params)
          costs[name] += alive * value
          if name == 'foot_stumble':
            stumble = value
        counts += alive
        if args.measure_contacts:
          # Use native collision pairs to identify which tread supports each foot.
          size = int(nacon.item())
          contacts = {name: value[:size].cpu().numpy() for name, value in contact_arrays.items()}
          current_alive = alive.cpu().numpy()
          current_stumble = stumble.cpu().numpy() > 0
          support = np.full((env.num_envs, 2), -1)
          closest = np.full((env.num_envs, 2), np.inf)
          edge_distance = np.full((env.num_envs, 2), np.inf)
          riser = np.zeros((env.num_envs, 2), dtype=bool)
          for pair, index, position, frame, distance in zip(
            contacts['geom'], contacts['worldid'], contacts['pos'], contacts['frame'], contacts['dist'],
            strict=True,
          ):
            if not current_alive[index] or min(pair) < 0 or distance > 0.001:
              continue
            a, b = pair
            if foot_by_geom[a] >= 0 and terrain_box[b]:
              foot, ground = foot_by_geom[a], b
            elif foot_by_geom[b] >= 0 and terrain_box[a]:
              foot, ground = foot_by_geom[b], a
            else:
              continue
            if not tread_box[ground]:
              continue
            normal = frame.reshape(3, 3)[0]
            if abs(normal[0]) > 0.8 and abs(normal[2]) < 0.5:
              riser[index, foot] = True
            top = geom_pos[ground, 2] + model.geom_size[ground, 2]
            if abs(normal[2]) < 0.8 or abs(position[2] - top) > 0.015:
              continue
            margin = model.geom_size[ground, 0] - abs(position[0] - geom_pos[ground, 0])
            if ground == support[index, foot]:
              closest[index, foot] = min(closest[index, foot], distance)
              edge_distance[index, foot] = min(edge_distance[index, foot], margin)
            elif distance < closest[index, foot]:
              closest[index, foot] = distance
              support[index, foot] = ground
              edge_distance[index, foot] = margin
          for index in np.flatnonzero(current_alive):
            trial = track[index]
            trial['valid_frames'] += 1
            trial['riser_contact_foot_frames'] += int(riser[index].sum())
            trial['stumble_frames'] += int(current_stumble[index])
            trial['stumble_with_riser_frames'] += int(current_stumble[index] and riser[index].any())
            for foot in range(2):
              if riser[index, foot] and not previous_riser[index, foot]:
                trial['riser_contact_starts'].append([step, foot])
              ground = support[index, foot]
              if ground == active_tread[index, foot]:
                candidate_tread[index, foot] = ground
                continue
              if ground != candidate_tread[index, foot]:
                candidate_tread[index, foot] = ground
                candidate_frame[index, foot] = step
                candidate_edge_distance[index, foot] = edge_distance[index, foot]
                continue
              # Require two samples of the same surface before declaring a transition.
              active_tread[index, foot] = ground
              if ground >= 0:
                trial['tread_contacts'].append({
                  'frame': int(candidate_frame[index, foot]), 'foot': foot, 'geom': int(ground),
                  'height_m': float(geom_pos[ground, 2] + model.geom_size[ground, 2]),
                  'edge_distance_m': float(candidate_edge_distance[index, foot]),
                })
          previous_riser = riser
        first = raw.scene['contact_forces'].compute_first_contact(raw.step_dt)
        for foot, sensor_name in enumerate(('left_height_scanner', 'right_height_scanner')):
          data = raw.scene[sensor_name].data
          ground = torch.where(data.distances >= 0, data.hit_pos_w[..., 2], -torch.inf).max(dim=-1).values
          event = first[:, foot] & alive & torch.isfinite(ground)
          contact_counts[:, foot] += event
          alternating = last_foot != foot
          difference = (ground - last_height).abs()
          same_height_events += event & alternating & (difference < 0.03)
          adjacent_height_events += event & alternating & (difference > 0.08) & (difference < 0.20)
          last_height = torch.where(event, ground, last_height)
          last_foot = torch.where(event, foot, last_foot)
        obs, _, dones, _ = env.step(policy(obs))
        for name in terminations:
          terminations[name] |= alive & raw.termination_manager.get_term(name)
        alive &= ~dones.bool()
      if (step + 1) % 100 == 0:
        print(f'{step + 1}/{args.steps}', flush=True)
    result = {'checkpoint': args.checkpoint, 'seed': args.seed, 'steps': args.steps,
              'height_m': args.height, 'tread_m': args.tread, 'terrains': {}}
    for name, mask in command.terrain_name_indices.items():
      result['terrains'][name] = {
        'max_forward_m': maximum_x[mask].tolist(),
        'minimum_goal_distance_m': minimum_distance[mask].tolist(),
        'survived': alive[mask].tolist(),
        'touchdowns_left_right': contact_counts[mask].tolist(),
        'alternating_same_surface_events': same_height_events[mask].tolist(),
        'alternating_adjacent_height_events': adjacent_height_events[mask].tolist(),
        'mean_raw_costs': {k: (v / counts.clamp(min=1))[mask].tolist() for k, v in costs.items()},
        'termination': {k: v[mask].tolist() for k, v in terminations.items()},
      }
      if args.measure_contacts:
        result['terrains'][name]['contact_trials'] = [track[i] for i in mask.nonzero().flatten().tolist()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)

  play.load_env_cfg = load
  play._run_headless_rollout = rollout
  try:
    play.run_play('Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0', play.PlayConfig(
      checkpoint_file=args.checkpoint, viewer='none', device='cuda:0', num_envs=6,
    ))
  finally:
    play.load_env_cfg = original_load
    play._run_headless_rollout = original_rollout


if __name__ == '__main__':
  main()
