"""Compact terminal logging for Instinct-RL training."""

from __future__ import annotations

import contextlib
import io
import statistics
from typing import Any

import torch
import torch.distributed as dist
from instinct_rl.runners import OnPolicyRunner


_PARKOUR_PREFIX = "Episode_Monitor/parkour_"
_PARKOUR_METRICS = (
  "success_rate",
  "max_forward_progress",
  "forward_progress",
  "stall_ratio",
  "time_to_success",
  "fall_rate",
  "illegal_contact_rate",
  "episode_count",
)
_DISPLAY_LOSSES = (
  "surrogate_loss",
  "value_loss",
  "distillation_loss",
  "estimator_loss",
  "kl_loss",
  "amp_total_loss",
  "amp_loss",
  "amp_grad_pen_loss",
  "hybrid_blind_distillation_loss",
  "hybrid_depth_distillation_loss",
  "hybrid_temporal_distillation_loss",
  "hybrid_attention_off_loss",
  "hybrid_attention_on_loss",
  "hybrid_attention_sparsity_loss",
)


def _as_float(value: Any) -> float:
  if isinstance(value, torch.Tensor):
    return float(value.detach().float().mean().item())
  return float(value)


def _mean_episode_infos(ep_infos: list[dict[str, Any]]) -> dict[str, float]:
  if not ep_infos:
    return {}
  means: dict[str, float] = {}
  for key in ep_infos[0]:
    values = [_as_float(ep_info[key]) for ep_info in ep_infos]
    means[key] = statistics.mean(values)
  return means


def _parkour_rows(ep_infos: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
  rows: dict[str, dict[str, float]] = {}
  for key, value in _mean_episode_infos(ep_infos).items():
    if not key.startswith(_PARKOUR_PREFIX):
      continue
    terrain_metric = key[len(_PARKOUR_PREFIX) :]
    for metric in _PARKOUR_METRICS:
      suffix = f"_{metric}"
      if terrain_metric.endswith(suffix):
        terrain_name = terrain_metric[: -len(suffix)]
        rows.setdefault(terrain_name, {})[metric] = value
        break
  return rows


class CompactOnPolicyRunner(OnPolicyRunner):
  """Keep full TensorBoard logging while printing a compact training summary."""

  def log(self, locs, width=100, pad=35):
    with contextlib.redirect_stdout(io.StringIO()):
      super().log(locs, width=width, pad=pad)

    if self.is_mp_rank_other_process():
      return

    iteration_time = locs["collection_time"] + locs["learn_time"]
    fps = int(self.num_steps_per_env * self.env.num_envs / iteration_time)
    if dist.is_initialized():
      fps *= dist.get_world_size()
    elapsed_iterations = self.current_learning_iteration + 1 - locs["start_iter"]
    remaining_iterations = locs["tot_iter"] - self.current_learning_iteration
    eta = self.tot_time / max(elapsed_iterations, 1) * remaining_iterations

    lines = [
      "#" * width,
      f"Iteration {self.current_learning_iteration}/{locs['tot_iter']} | "
      f"{fps:,} steps/s | {iteration_time:.2f}s | "
      f"steps {self.tot_timesteps:,} | ETA {eta / 3600.0:.1f}h",
    ]

    if locs["rewbuffer"] and len(locs["rewbuffer"][0]) > 0:
      mean_reward = statistics.mean(
        statistics.mean(reward_buffer) for reward_buffer in locs["rewbuffer"]
      )
      lines.append(
        f"Train | reward {mean_reward:.3f} | "
        f"episode length {statistics.mean(locs['lenbuffer']):.1f} | "
        f"noise std {self.alg.actor_critic.action_std.mean().item():.3f} | "
        f"lr {self.alg.learning_rate:.2e}"
      )

    losses = [
      f"{name.removesuffix('_loss')} {_as_float(locs['losses'][name]):.4f}"
      for name in _DISPLAY_LOSSES
      if name in locs["losses"]
    ]
    if losses:
      lines.append("Loss  | " + " | ".join(losses))

    rows = _parkour_rows(locs["ep_infos"])
    active_rows = {
      name: metrics
      for name, metrics in rows.items()
      if metrics.get("episode_count", 0.0) > 0.0
    }
    if active_rows:
      total_episodes = sum(metrics["episode_count"] for metrics in active_rows.values())
      total_successes = sum(
        metrics["episode_count"] * metrics.get("success_rate", 0.0)
        for metrics in active_rows.values()
      )

      def weighted(metric: str) -> float:
        return sum(
          values.get(metric, 0.0) * values["episode_count"]
          for values in active_rows.values()
        ) / total_episodes

      mean_time_to_success = sum(
        values.get("time_to_success", 0.0)
        * values["episode_count"]
        * values.get("success_rate", 0.0)
        for values in active_rows.values()
      ) / max(total_successes, 1.0)
      lines.extend(
        (
          "Parkour overall | "
          f"success {weighted('success_rate') * 100.0:5.1f}% | "
          f"progress {weighted('forward_progress'):5.2f}m | "
          f"stall {weighted('stall_ratio') * 100.0:5.1f}% | "
          f"time {mean_time_to_success:4.1f}s | "
          f"fall {weighted('fall_rate') * 100.0:5.1f}% | "
          f"illegal {weighted('illegal_contact_rate') * 100.0:5.1f}%",
          "Terrain                         Success  Progress   Stall    Time    Fall  Illegal",
        )
      )
      for terrain_name, metrics in active_rows.items():
        lines.append(
          f"{terrain_name:<31} "
          f"{metrics.get('success_rate', 0.0) * 100.0:6.1f}% "
          f"{metrics.get('forward_progress', 0.0):8.2f}m "
          f"{metrics.get('stall_ratio', 0.0) * 100.0:6.1f}% "
          f"{metrics.get('time_to_success', 0.0):6.2f}s "
          f"{metrics.get('fall_rate', 0.0) * 100.0:6.1f}% "
          f"{metrics.get('illegal_contact_rate', 0.0) * 100.0:7.1f}%"
        )

    print("\n".join(lines))
