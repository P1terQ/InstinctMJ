"""Collect teacher rollout segments for route parkour segment-matching distillation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from mjlab.utils.torch import configure_torch_backends

import instinct_mj.tasks  # noqa: F401
from instinct_mj.envs import InstinctRlEnv
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.segment_matching import build_matching_features, build_segment_database
from instinct_mj.tasks.registry import list_tasks, load_env_cfg, load_instinct_rl_cfg, load_runner_cls


@dataclass
class CollectRouteSegmentsCfg:
  task: str = "Instinct-Parkour-Route-Teacher-Go2-v1"
  checkpoint_file: str = ""
  output_file: str = "logs/instinct_rl/segments/go2_teacher_segments.pt"
  device: str = "cuda:0"
  num_envs: int = 512
  num_steps: int = 20000
  segment_length: int = 24
  segment_stride: int = 1
  max_segments: int | None = 200000
  seed: int = 42
  feature_components: tuple[str, ...] = (
    "height_scan",
    "command",
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "foot_contact",
  )


def _flush_episode(
  *,
  env_id: int,
  episode_features: list[list[torch.Tensor]],
  episode_actions: list[list[torch.Tensor]],
  completed_features: list[torch.Tensor],
  completed_actions: list[torch.Tensor],
) -> None:
  if len(episode_features[env_id]) > 0:
    completed_features.append(torch.stack(episode_features[env_id], dim=0))
    completed_actions.append(torch.stack(episode_actions[env_id], dim=0))
  episode_features[env_id].clear()
  episode_actions[env_id].clear()


def main() -> None:
  cfg = tyro.cli(CollectRouteSegmentsCfg)
  if cfg.task not in list_tasks():
    raise ValueError(f"Unknown task '{cfg.task}'. Available tasks: {list_tasks()}")
  if not cfg.checkpoint_file:
    raise ValueError("--checkpoint-file must point to a trained privileged teacher checkpoint.")
  checkpoint = Path(cfg.checkpoint_file).expanduser().resolve()
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

  configure_torch_backends()
  env_cfg = load_env_cfg(cfg.task, play=False)
  agent_cfg = load_instinct_rl_cfg(cfg.task)
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.seed = cfg.seed
  agent_cfg.device = cfg.device
  agent_cfg.seed = cfg.seed

  env = InstinctRlEnv(cfg=env_cfg, device=cfg.device)
  vec_env = InstinctRlVecEnvWrapper(
    env,
    policy_group=agent_cfg.policy_observation_group,
    critic_group=agent_cfg.critic_observation_group,
  )
  runner_cls = load_runner_cls(cfg.task)
  if runner_cls is None:
    from instinct_rl.runners import OnPolicyRunner

    runner_cls = OnPolicyRunner
  runner = runner_cls(vec_env, agent_cfg.to_dict(), log_dir=None, device=cfg.device)
  runner.load(str(checkpoint))
  policy = runner.get_inference_policy(device=cfg.device)
  obs_format = vec_env.get_obs_format()
  critic_segments = obs_format.get("critic", obs_format["policy"])

  obs, extras = vec_env.get_observations()
  obs = obs.to(cfg.device)
  critic_obs = extras["observations"].get("critic", obs).to(cfg.device)

  episode_features: list[list[torch.Tensor]] = [[] for _ in range(vec_env.num_envs)]
  episode_actions: list[list[torch.Tensor]] = [[] for _ in range(vec_env.num_envs)]
  completed_features: list[torch.Tensor] = []
  completed_actions: list[torch.Tensor] = []

  with torch.inference_mode():
    for step in range(cfg.num_steps):
      actions = policy(obs).detach()
      features = build_matching_features(critic_obs, critic_segments, cfg.feature_components).detach()
      for env_id in range(vec_env.num_envs):
        episode_features[env_id].append(features[env_id].cpu())
        episode_actions[env_id].append(actions[env_id].cpu())

      obs, _rewards, dones, infos = vec_env.step(actions)
      obs = obs.to(cfg.device)
      critic_obs = infos["observations"].get("critic", obs).to(cfg.device)

      done_ids = dones.nonzero(as_tuple=False).flatten().tolist()
      for env_id in done_ids:
        _flush_episode(
          env_id=env_id,
          episode_features=episode_features,
          episode_actions=episode_actions,
          completed_features=completed_features,
          completed_actions=completed_actions,
        )
      if (step + 1) % 1000 == 0:
        print(
          f"[INFO] collected steps={step + 1}, completed_episodes={len(completed_features)}, "
          f"live_buffers={sum(len(items) for items in episode_features)}"
        )

  for env_id in range(vec_env.num_envs):
    _flush_episode(
      env_id=env_id,
      episode_features=episode_features,
      episode_actions=episode_actions,
      completed_features=completed_features,
      completed_actions=completed_actions,
    )

  database = build_segment_database(
    features=completed_features,
    actions=completed_actions,
    feature_components=cfg.feature_components,
    segment_length=cfg.segment_length,
    segment_stride=cfg.segment_stride,
    max_segments=cfg.max_segments,
  )
  output = Path(cfg.output_file).expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  database.update(
    {
      "source_task": cfg.task,
      "source_checkpoint": str(checkpoint),
      "num_envs": cfg.num_envs,
      "num_steps": cfg.num_steps,
    }
  )
  torch.save(database, output)
  print(
    f"[INFO] Saved {database['num_segments']} segments "
    f"with length={database['segment_length']} to {output}"
  )


if __name__ == "__main__":
  main()

