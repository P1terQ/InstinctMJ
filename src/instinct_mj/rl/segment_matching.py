"""Teacher-rollout segment matching for depth-belief parkour students."""

from __future__ import annotations

import copy
import math
import os
from collections import OrderedDict, defaultdict, namedtuple
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from instinct_rl.algorithms.ppo import PPO
from instinct_rl.storage.rollout_storage import RolloutStorage
from instinct_rl.utils import unpad_trajectories
from instinct_rl.utils.utils import get_subobs_size

from .compact_runner import CompactOnPolicyRunner


def _schedule(option: str | float, iteration_scale: int):
  if not isinstance(option, str):
    value = float(option)
    return lambda _iteration: value
  if option == "linear":
    return lambda iteration: max(0.0, 1.0 - iteration / max(iteration_scale, 1))
  if option == "exp":
    return lambda iteration: max(0.0, (1.0 - 1.0 / max(iteration_scale, 1)) ** iteration)
  if option == "tanh":
    return lambda iteration: max(
      0.0,
      0.5 * (1.0 - math.tanh((iteration - iteration_scale) / max(iteration_scale, 1))),
    )
  raise ValueError(f"Unknown schedule option: {option}")


def build_component_slices(segments: Mapping[str, tuple[int, ...]]) -> dict[str, slice]:
  slices: dict[str, slice] = {}
  start = 0
  for name, shape in segments.items():
    size = math.prod(shape)
    slices[name] = slice(start, start + size)
    start += size
  return slices


def build_matching_features(
  observations: torch.Tensor,
  obs_segments: Mapping[str, tuple[int, ...]],
  component_names: Sequence[str],
) -> torch.Tensor:
  slices = build_component_slices(obs_segments)
  missing = [name for name in component_names if name not in slices]
  if missing:
    raise KeyError(
      f"Missing matching feature components {missing}. Available components: {list(obs_segments.keys())}"
    )
  return torch.cat([observations[..., slices[name]].reshape(*observations.shape[:-1], -1) for name in component_names], dim=-1)


class SegmentActionLabelRollout(RolloutStorage):
  """Rollout storage with matched teacher-segment action labels."""

  class Transition(RolloutStorage.Transition):
    def __init__(self):
      super().__init__()
      self.action_labels = None

  MiniBatch = namedtuple(
    "MiniBatch",
    [
      *RolloutStorage.MiniBatch._fields,
      "action_labels",
    ],
  )

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.action_labels = torch.zeros_like(self.actions)

  def add_transitions(self, transition: Transition):
    if transition.action_labels is None:
      raise RuntimeError("SegmentActionLabelRollout requires transition.action_labels.")
    self.action_labels[self.step].copy_(transition.action_labels)
    return super().add_transitions(transition)

  def clear(self):
    return super().clear()

  def get_minibatch_from_selection(self, T_select, B_select, padded_B_slice=None, prev_done_mask=None):
    minibatch = super().get_minibatch_from_selection(T_select, B_select, padded_B_slice, prev_done_mask)
    action_labels = self.action_labels[T_select, B_select]
    return SegmentActionLabelRollout.MiniBatch(*minibatch, action_labels)


class TeacherSegmentDatabase:
  """GPU resident nearest-neighbor database of successful teacher rollout segments."""

  def __init__(
    self,
    path: str | os.PathLike[str],
    *,
    device: str | torch.device,
    feature_components: Sequence[str] | None = None,
    max_segments: int | None = None,
  ):
    self.path = str(Path(path).expanduser())
    raw = torch.load(self.path, map_location=device, weights_only=False)
    if "matching_features" in raw:
      matching_features = raw["matching_features"]
    elif "features" in raw:
      matching_features = raw["features"]
    else:
      raise KeyError("Segment database must contain 'matching_features' or 'features'.")

    if "action_sequences" in raw:
      action_sequences = raw["action_sequences"]
    elif "actions" in raw:
      action_sequences = raw["actions"]
    elif "action_labels" in raw:
      action_sequences = raw["action_labels"]
    else:
      raise KeyError("Segment database must contain 'action_sequences', 'actions', or 'action_labels'.")

    matching_features = torch.as_tensor(matching_features, device=device, dtype=torch.float32)
    action_sequences = torch.as_tensor(action_sequences, device=device, dtype=torch.float32)
    if action_sequences.ndim == 2:
      action_sequences = action_sequences.unsqueeze(1)
    if action_sequences.ndim != 3:
      raise ValueError(f"Expected action sequences [N, K, A], got shape {tuple(action_sequences.shape)}.")
    if matching_features.shape[0] != action_sequences.shape[0]:
      raise ValueError(
        "matching_features and action_sequences must have the same first dimension, got "
        f"{matching_features.shape[0]} and {action_sequences.shape[0]}."
      )

    if max_segments is not None and matching_features.shape[0] > max_segments:
      indices = torch.randperm(matching_features.shape[0], device=device)[:max_segments]
      matching_features = matching_features[indices]
      action_sequences = action_sequences[indices]

    self.feature_components = tuple(feature_components or raw.get("feature_components", ()))
    self.matching_features = matching_features
    self.action_sequences = action_sequences
    self.feature_mean = torch.as_tensor(
      raw.get("feature_mean", matching_features.mean(dim=0)),
      device=device,
      dtype=torch.float32,
    )
    self.feature_std = torch.as_tensor(
      raw.get("feature_std", matching_features.std(dim=0)),
      device=device,
      dtype=torch.float32,
    ).clamp_min(1.0e-6)
    self.normalized_features = self.normalize(matching_features)

  @property
  def num_segments(self) -> int:
    return int(self.matching_features.shape[0])

  @property
  def segment_length(self) -> int:
    return int(self.action_sequences.shape[1])

  def normalize(self, features: torch.Tensor) -> torch.Tensor:
    return (features - self.feature_mean) / self.feature_std

  def nearest(self, features: torch.Tensor, *, chunk_size: int = 65536) -> tuple[torch.Tensor, torch.Tensor]:
    query = self.normalize(features)
    best_distance = torch.full((query.shape[0],), float("inf"), device=query.device)
    best_index = torch.zeros((query.shape[0],), dtype=torch.long, device=query.device)
    for start in range(0, self.normalized_features.shape[0], chunk_size):
      candidates = self.normalized_features[start : start + chunk_size]
      distance = torch.cdist(query, candidates, p=2.0)
      chunk_distance, chunk_index = torch.min(distance, dim=1)
      improved = chunk_distance < best_distance
      best_distance = torch.where(improved, chunk_distance, best_distance)
      best_index = torch.where(improved, chunk_index + start, best_index)
    return best_index, best_distance


class SegmentMatchingPPO(PPO):
  """PPO with teacher-rollout segment matching labels."""

  def __init__(
    self,
    *args,
    database_path: str | None = None,
    matching_feature_components: Sequence[str] = (
      "height_scan",
      "command",
      "base_lin_vel",
      "base_ang_vel",
      "projected_gravity",
      "foot_contact",
    ),
    max_database_segments: int | None = None,
    match_chunk_size: int = 65536,
    segment_act_prob: str | float = "linear",
    segment_act_prob_scale: int = 5000,
    resample_segment_act_each_step: bool = True,
    using_ppo: bool = True,
    distillation_loss_coef: str | float = 1.0,
    distillation_loss_scale: int = 10000,
    distill_target: str = "mse_sum",
    **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self.database_path = database_path
    self.matching_feature_components = tuple(matching_feature_components)
    self.max_database_segments = max_database_segments
    self.match_chunk_size = int(match_chunk_size)
    self.segment_act_prob = _schedule(segment_act_prob, int(segment_act_prob_scale))
    self.resample_segment_act_each_step = bool(resample_segment_act_each_step)
    self.using_ppo = bool(using_ppo)
    self.distillation_loss_coef_schedule = _schedule(distillation_loss_coef, int(distillation_loss_scale))
    self.distill_target = distill_target

    self.segment_database: TeacherSegmentDatabase | None = None
    self._critic_segments: OrderedDict[str, tuple[int, ...]] | None = None
    self._active_segment_indices: torch.Tensor | None = None
    self._active_segment_offsets: torch.Tensor | None = None
    self._use_segment_act_mask: torch.Tensor | None = None
    self._last_match_distance: torch.Tensor | None = None
    if database_path:
      self.segment_database = TeacherSegmentDatabase(
        database_path,
        device=self.device,
        feature_components=self.matching_feature_components,
        max_segments=max_database_segments,
      )
      if self.segment_database.feature_components and self.segment_database.feature_components != self.matching_feature_components:
        raise ValueError(
          "Configured matching_feature_components do not match database feature_components: "
          f"{self.matching_feature_components} vs {self.segment_database.feature_components}"
        )
      print(
        "[INFO] Loaded segment database "
        f"{self.segment_database.num_segments}x{self.segment_database.segment_length} from {self.segment_database.path}"
      )
    else:
      print("[INFO] SegmentMatchingPPO initialized without database_path. Inference-only use is allowed.")

  def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
    self.transition = SegmentActionLabelRollout.Transition()
    obs_size = get_subobs_size(obs_format["policy"])
    critic_obs_size = get_subobs_size(obs_format.get("critic")) if "critic" in obs_format else None
    self.storage = SegmentActionLabelRollout(
      num_envs,
      num_transitions_per_env,
      [obs_size],
      [critic_obs_size],
      [num_actions],
      num_rewards=num_rewards,
      device=self.device,
    )
    self._critic_segments = OrderedDict(obs_format.get("critic", obs_format["policy"]))

  def _require_database(self) -> TeacherSegmentDatabase:
    if self.segment_database is None:
      raise RuntimeError("SegmentMatchingPPO training requires --agent.algorithm.database_path.")
    return self.segment_database

  @torch.no_grad()
  def _match_segment_actions(self, critic_obs: torch.Tensor) -> torch.Tensor:
    database = self._require_database()
    if self._critic_segments is None:
      raise RuntimeError("SegmentMatchingPPO.init_storage must be called before rollout.")
    batch_size = critic_obs.shape[0]
    if self._active_segment_indices is None:
      self._active_segment_indices = torch.zeros(batch_size, dtype=torch.long, device=self.device)
      self._active_segment_offsets = torch.full(
        (batch_size,),
        database.segment_length,
        dtype=torch.long,
        device=self.device,
      )
      self._use_segment_act_mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

    assert self._active_segment_offsets is not None
    need_match = self._active_segment_offsets >= database.segment_length
    if torch.any(need_match):
      features = build_matching_features(
        critic_obs[need_match],
        self._critic_segments,
        self.matching_feature_components,
      )
      matched_indices, matched_distance = database.nearest(features, chunk_size=self.match_chunk_size)
      self._active_segment_indices[need_match] = matched_indices
      self._active_segment_offsets[need_match] = 0
      if self._last_match_distance is None:
        self._last_match_distance = torch.zeros(batch_size, device=self.device)
      self._last_match_distance[need_match] = matched_distance

    labels = database.action_sequences[
      self._active_segment_indices,
      self._active_segment_offsets.clamp(max=database.segment_length - 1),
    ]
    self._active_segment_offsets += 1
    return labels

  def act(self, obs, critic_obs):
    actions = super().act(obs, critic_obs)
    if critic_obs is None:
      raise RuntimeError("Segment matching requires critic observations for privileged matching features.")
    self.transition.action_labels = self._match_segment_actions(critic_obs).detach()

    assert self._use_segment_act_mask is not None
    if self.resample_segment_act_each_step:
      self._use_segment_act_mask = (
        torch.rand(obs.shape[0], device=self.device) < self.segment_act_prob(self.current_learning_iteration)
      )
    actions[self._use_segment_act_mask] = self.transition.action_labels[self._use_segment_act_mask]
    return actions

  def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
    return_ = super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)
    done_mask = dones.to(dtype=torch.bool)
    if self._active_segment_offsets is not None:
      database = self._require_database()
      self._active_segment_offsets[done_mask] = database.segment_length
    if self._use_segment_act_mask is not None and not self.resample_segment_act_each_step:
      self._use_segment_act_mask[done_mask] = (
        torch.rand(done_mask.sum(), device=self.device) < self.segment_act_prob(self.current_learning_iteration)
      )
    infos.setdefault("step", {})
    infos["step"]["segment_act_prob"] = torch.tensor(
      self.segment_act_prob(self.current_learning_iteration),
      device=self.device,
    )
    if self._last_match_distance is not None:
      infos["step"]["segment_match_distance"] = self._last_match_distance.detach()
    return return_

  def compute_returns(self, last_critic_obs):
    if not self.using_ppo:
      return
    return super().compute_returns(last_critic_obs)

  def _align_action_labels(
    self,
    action_mean: torch.Tensor,
    action_labels: torch.Tensor,
    masks: torch.Tensor | None,
  ) -> torch.Tensor:
    if action_labels.shape == action_mean.shape:
      return action_labels
    if masks is not None and action_labels.ndim == 3:
      unpadded_labels = unpad_trajectories(action_labels, masks)
      if unpadded_labels.shape == action_mean.shape:
        return unpadded_labels
    raise ValueError(
      f"Action labels shape {tuple(action_labels.shape)} does not match action mean "
      f"{tuple(action_mean.shape)}."
    )

  def compute_distill_loss(self, action_mean: torch.Tensor, action_labels: torch.Tensor) -> torch.Tensor:
    if self.distill_target == "real":
      return torch.norm(action_mean - action_labels, dim=-1)
    if self.distill_target == "mse_sum":
      return F.mse_loss(action_mean, action_labels, reduction="none").sum(dim=-1)
    if self.distill_target == "l1":
      return torch.norm(action_mean - action_labels, dim=-1, p=1)
    if self.distill_target == "max_log_prob":
      return -self.actor_critic.get_actions_log_prob(action_labels)
    raise ValueError(f"Unknown distill_target: {self.distill_target}")

  def compute_losses(self, minibatch):
    if self.using_ppo:
      losses, inter_vars, stats = super().compute_losses(minibatch)
    else:
      losses = {}
      inter_vars = {}
      stats = {}
      self.actor_critic.act(
        minibatch.obs,
        masks=minibatch.masks,
        hidden_states=getattr(minibatch.hidden_states, "actor", None),
      )

    action_labels = self._align_action_labels(
      self.actor_critic.action_mean,
      minibatch.action_labels,
      minibatch.masks,
    )
    dist_loss = self.compute_distill_loss(self.actor_critic.action_mean, action_labels)
    coef = self.distillation_loss_coef_schedule(self.current_learning_iteration)
    losses["segment_distillation_loss"] = dist_loss.mean() * coef
    stats["segment_distillation_coef"] = torch.tensor(coef, device=self.device)
    stats["segment_action_l1"] = torch.norm(
      self.actor_critic.action_mean.detach() - action_labels,
      dim=-1,
      p=1,
    ).mean()
    return losses, inter_vars, stats


class SegmentMatchingRunner(CompactOnPolicyRunner):
  """Register SegmentMatchingPPO without modifying the external instinct_rl package."""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    train_cfg = copy.deepcopy(train_cfg)
    if log_dir is not None and not train_cfg["algorithm"].get("database_path"):
      raise ValueError(
        "Segment-matching student training requires --agent.algorithm.database_path "
        "pointing to a collected teacher segment database."
      )
    import instinct_rl.algorithms as algorithms

    algorithms.SegmentMatchingPPO = SegmentMatchingPPO
    super().__init__(env, train_cfg, log_dir=log_dir, device=device)


def build_segment_database(
  *,
  features: list[torch.Tensor],
  actions: list[torch.Tensor],
  feature_components: Sequence[str],
  segment_length: int,
  segment_stride: int,
  max_segments: int | None = None,
) -> dict[str, Any]:
  if len(features) != len(actions):
    raise ValueError("features and actions must have the same number of episodes.")
  matching_features: list[torch.Tensor] = []
  action_sequences: list[torch.Tensor] = []
  for episode_features, episode_actions in zip(features, actions, strict=True):
    episode_len = min(episode_features.shape[0], episode_actions.shape[0])
    if episode_len < segment_length:
      continue
    for start in range(0, episode_len - segment_length + 1, segment_stride):
      matching_features.append(episode_features[start])
      action_sequences.append(episode_actions[start : start + segment_length])

  if not matching_features:
    raise RuntimeError("No valid teacher segments were collected.")
  feature_tensor = torch.stack(matching_features, dim=0).float()
  action_tensor = torch.stack(action_sequences, dim=0).float()
  if max_segments is not None and feature_tensor.shape[0] > max_segments:
    indices = torch.randperm(feature_tensor.shape[0])[:max_segments]
    feature_tensor = feature_tensor[indices]
    action_tensor = action_tensor[indices]
  return {
    "matching_features": feature_tensor,
    "action_sequences": action_tensor,
    "feature_components": tuple(feature_components),
    "feature_mean": feature_tensor.mean(dim=0),
    "feature_std": feature_tensor.std(dim=0).clamp_min(1.0e-6),
    "segment_length": int(segment_length),
    "segment_stride": int(segment_stride),
    "num_segments": int(feature_tensor.shape[0]),
  }
