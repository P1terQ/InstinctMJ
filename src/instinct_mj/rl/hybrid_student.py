"""Hybrid blind/perceptive teacher distillation for G1 parkour."""

from __future__ import annotations

import copy
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from mjlab.utils.lab_api.string import resolve_matching_names_values
from instinct_rl import modules
from instinct_rl.algorithms.ppo import PPO
from instinct_rl.modules.actor_critic import ActorCritic, get_activation
from instinct_rl.modules.conv2d import Conv2dHeadModel
from instinct_rl.storage.rollout_storage import ActionLabelRollout
from instinct_rl.utils.utils import get_subobs_by_components, get_subobs_size


_REPO_ROOT = Path(__file__).resolve().parents[3]

_TERRAIN_GROUP_NAMES = ("blind", "gap", "stairs", "boxes", "slope")
_TERRAIN_GROUP_TERRAINS = {
  1: ("square_gaps",),
  2: (
    "pyramid_stairs",
    "pyramid_stairs_high",
    "pyramid_stairs_inv",
    "pyramid_stairs_inv_high",
  ),
  3: ("boxes", "dense_boxes", "step"),
  4: ("hf_pyramid_slope_inv", "hf_pyramid_slope"),
}


def _resolve_checkpoint_path(checkpoint: str) -> Path:
  path = Path(checkpoint).expanduser()
  if not path.is_absolute():
    path = _REPO_ROOT / path
  return path.resolve()


def _mlp(input_dim: int, hidden_dims: tuple[int, ...] | list[int], output_dim: int, activation: str) -> nn.Sequential:
  layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dims[0]), get_activation(activation)]
  for index, hidden_dim in enumerate(hidden_dims):
    if index == len(hidden_dims) - 1:
      layers.append(nn.Linear(hidden_dim, output_dim))
    else:
      layers.extend((nn.Linear(hidden_dim, hidden_dims[index + 1]), get_activation(activation)))
  return nn.Sequential(*layers)


class RecurrentDepthBackbone(nn.Module):
  """Encode ordered depth frames and aggregate them with a GRU."""

  def __init__(self, depth_shape: tuple[int, ...], config: dict[str, Any], latent_size: int):
    super().__init__()
    frames, height, width = (int(value) for value in depth_shape)
    if frames <= 0:
      raise ValueError("RecurrentDepthBackbone requires at least one depth frame.")
    channels = list(config["channels"])
    kernels = list(config["kernel_sizes"])
    strides = list(config["strides"])
    paddings = list(config["paddings"])
    use_maxpool = bool(config.get("use_maxpool", False))
    if not (len(channels) == len(kernels) == len(strides) == len(paddings)):
      raise ValueError("Depth convolution configuration lengths must match.")
    layers: list[nn.Module] = []
    in_channels = 1
    for out_channels, kernel, stride, padding in zip(channels, kernels, strides, paddings):
      layers.extend((nn.Conv2d(in_channels, out_channels, kernel, stride, padding), nn.ReLU()))
      if use_maxpool:
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
      in_channels = out_channels
    layers.extend((nn.Conv2d(in_channels, latent_size, kernel_size=1), nn.ReLU()))
    self.frame_encoder = nn.Sequential(*layers)
    with torch.no_grad():
      feature_size = self.frame_encoder(torch.zeros(1, 1, height, width)).numel()
    self.frame_projection = nn.Linear(feature_size, latent_size)
    self.gru = nn.GRU(latent_size, latent_size, batch_first=True)
    nn.init.zeros_(self.frame_projection.weight)
    nn.init.zeros_(self.frame_projection.bias)
    for name, parameter in self.gru.named_parameters():
      if "bias" in name:
        nn.init.zeros_(parameter)

  def forward(self, depth: torch.Tensor) -> torch.Tensor:
    batch, frames, height, width = depth.shape
    frame_features = self.frame_encoder(depth.reshape(batch * frames, 1, height, width))
    frame_features = self.frame_projection(frame_features.flatten(1)).reshape(batch, frames, -1)
    sequence, _ = self.gru(frame_features)
    return sequence[:, -1]


class HybridDepthStudent(ActorCritic):
  """Hybrid actor with attention, recurrent, or teacher CNN depth features."""

  def __init__(
    self,
    obs_format: dict[str, dict[str, tuple[int, ...]]],
    num_actions: int,
    depth_latent_size: int = 128,
    actor_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
    critic_hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
    activation: str = "elu",
    init_noise_std: float = 1.0,
    depth_encoder_config: dict[str, Any] | None = None,
    recurrent_depth: bool = False,
    teacher_depth_encoder: bool = False,
    blind_mode: bool = False,
    native_amp_actor: bool = False,
    **kwargs: Any,
  ):
    nn.Module.__init__(self)
    self._obs_format = obs_format
    self._obs_segments = obs_format["policy"]
    self._critic_obs_segments = obs_format.get("critic", self._obs_segments)
    self.num_actions = num_actions
    self.activation = activation
    self.depth_latent_size = depth_latent_size
    self.blind_mode = blind_mode
    self.recurrent_depth = recurrent_depth
    self.teacher_depth_encoder = teacher_depth_encoder
    self.native_amp_actor = native_amp_actor
    if native_amp_actor and not teacher_depth_encoder:
      raise ValueError("Native AMP actor requires the teacher depth encoder architecture.")
    if teacher_depth_encoder and (recurrent_depth or blind_mode):
      raise ValueError("Teacher CNN depth encoding requires recurrent_depth=False and blind_mode=False.")
    self.depth_component = "depth_image"
    if self.depth_component not in self._obs_segments:
      raise ValueError("HybridDepthStudent requires a policy `depth_image` observation term.")

    self._policy_proprio_segments = OrderedDict(
      (name, shape) for name, shape in self._obs_segments.items() if name != self.depth_component
    )
    if native_amp_actor:
      if self._obs_segments.get("amp_proprio") != (384,):
        raise ValueError("Native AMP actor requires four 96-dimensional frames in amp_proprio.")
      self._policy_proprio_segments = OrderedDict(amp_proprio=(384,))
    self._critic_proprio_segments = OrderedDict(
      (name, shape) for name, shape in self._critic_obs_segments.items() if name != self.depth_component
    )
    config = copy.deepcopy(depth_encoder_config or {})
    config.setdefault("class_name", "Conv2dHeadModel")
    config.setdefault("channels", [4])
    config.setdefault("kernel_sizes", [3])
    config.setdefault("strides", [1])
    config.setdefault("hidden_sizes", [256, 256])
    config.setdefault("paddings", [1])
    config.setdefault("nonlinearity", "ReLU")
    config.setdefault("use_maxpool", True)
    config.pop("component_names", None)
    config.pop("takeout_input_components", None)
    config.pop("class_name", None)
    config.pop("output_size", None)
    depth_shape = self._obs_segments[self.depth_component]
    if self.teacher_depth_encoder:
      hidden_sizes = list(config.pop("hidden_sizes")) + [depth_latent_size]
      self.depth_encoder = Conv2dHeadModel(
        image_shape=depth_shape, hidden_sizes=hidden_sizes, output_size=None, **config
      )
    elif self.recurrent_depth:
      self.depth_encoder = RecurrentDepthBackbone(depth_shape, config, depth_latent_size)
    else:
      self.depth_encoder = self._build_depth_encoder(depth_shape, config, depth_latent_size)
    self.critic_depth_encoder = copy.deepcopy(self.depth_encoder)
    self.policy_proprio_dim = get_subobs_size(self._policy_proprio_segments)
    self.critic_proprio_dim = get_subobs_size(self._critic_proprio_segments)
    self.actor = _mlp(self.policy_proprio_dim + depth_latent_size, actor_hidden_dims, num_actions, activation)
    self.critic = _mlp(self.critic_proprio_dim + depth_latent_size, critic_hidden_dims, 1, activation)
    if not (self.recurrent_depth or self.teacher_depth_encoder):
      self.policy_query = nn.Linear(self.policy_proprio_dim, depth_latent_size)
      self.policy_key = nn.Linear(depth_latent_size, depth_latent_size)
      self.policy_value = nn.Linear(depth_latent_size, depth_latent_size)
      self.critic_query = nn.Linear(self.critic_proprio_dim, depth_latent_size)
      self.critic_key = nn.Linear(depth_latent_size, depth_latent_size)
      self.critic_value = nn.Linear(depth_latent_size, depth_latent_size)
      self.policy_null_key = nn.Parameter(torch.zeros(depth_latent_size))
      self.critic_null_key = nn.Parameter(torch.zeros(depth_latent_size))
    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    self.distribution = None
    self.last_attention = None
    self.last_visual_mass = None
    torch.distributions.Normal.set_default_validate_args(False)

  @staticmethod
  def _build_depth_encoder(depth_shape, config, output_channels):
    channels = list(config.pop("channels"))
    kernels = list(config.pop("kernel_sizes"))
    strides = list(config.pop("strides"))
    paddings = list(config.pop("paddings"))
    use_maxpool = bool(config.pop("use_maxpool", False))
    layers = []
    in_channels = int(depth_shape[0])
    for out_channels, kernel, stride, padding in zip(channels, kernels, strides, paddings):
      layers.extend((nn.Conv2d(in_channels, out_channels, kernel, stride, padding), nn.ReLU()))
      if use_maxpool:
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
      in_channels = out_channels
    layers.append(nn.Conv2d(in_channels, output_channels, kernel_size=1))
    layers.append(nn.ReLU())
    return nn.Sequential(*layers)

  def _features(self, observations: torch.Tensor, critic: bool = False):
    segments = self._critic_obs_segments if critic else self._obs_segments
    proprio_segments = self._critic_proprio_segments if critic else self._policy_proprio_segments
    proprio = get_subobs_by_components(observations, list(proprio_segments), segments)
    depth = get_subobs_by_components(observations, [self.depth_component], segments)
    depth_shape = segments[self.depth_component]
    depth = depth.reshape(-1, *depth_shape)
    encoder = self.critic_depth_encoder if critic else self.depth_encoder
    depth_features = encoder(depth)
    return proprio, depth_features

  @property
  def obs_segments(self):
    return self._obs_segments

  @property
  def critic_obs_segments(self):
    return self._critic_obs_segments

  def _attend(self, proprio, depth_features, critic=False):
    query_layer = self.critic_query if critic else self.policy_query
    key_layer = self.critic_key if critic else self.policy_key
    value_layer = self.critic_value if critic else self.policy_value
    null_key = self.critic_null_key if critic else self.policy_null_key
    batch, channels, height, width = depth_features.shape
    tokens = depth_features.flatten(2).transpose(1, 2)
    keys = key_layer(tokens)
    values = value_layer(tokens)
    query = query_layer(proprio).unsqueeze(1)
    null_keys = null_key.view(1, 1, -1).expand(batch, -1, -1)
    keys = torch.cat((null_keys, keys), dim=1)
    logits = torch.bmm(query, keys.transpose(1, 2)) / (self.depth_latent_size ** 0.5)
    attention = torch.softmax(logits, dim=-1)
    visual_feature = torch.bmm(attention[:, :, 1:], values).squeeze(1)
    attention = attention.squeeze(1)
    visual_mass = 1.0 - attention[:, 0:1]
    return visual_feature, attention, visual_mass

  def _actor_input(self, observations: torch.Tensor):
    proprio, depth_features = self._features(observations)
    if self.recurrent_depth or self.teacher_depth_encoder:
      return torch.cat((proprio, depth_features), dim=-1), None, None
    if self.blind_mode:
      visual_feature = torch.zeros(
        (observations.shape[0], self.depth_latent_size), device=observations.device, dtype=observations.dtype
      )
      attention = torch.zeros(
        (observations.shape[0], depth_features.shape[-2] * depth_features.shape[-1] + 1),
        device=observations.device,
        dtype=observations.dtype,
      )
      attention[:, 0] = 1.0
      visual_mass = torch.zeros((observations.shape[0], 1), device=observations.device, dtype=observations.dtype)
    else:
      visual_feature, attention, visual_mass = self._attend(proprio, depth_features)
    return torch.cat((proprio, visual_feature), dim=-1), attention, visual_mass

  def update_distribution(self, observations: torch.Tensor) -> None:
    actor_input, attention, visual_mass = self._actor_input(observations)
    self.last_attention = attention
    self.last_visual_mass = visual_mass
    mean = self.actor(actor_input)
    self.distribution = torch.distributions.Normal(mean, torch.clamp_min(self.std, 1.0e-6).expand_as(mean))

  def act(self, observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    self.update_distribution(observations)
    return self.distribution.sample()

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    actor_input, attention, visual_mass = self._actor_input(observations)
    self.last_attention = attention
    self.last_visual_mass = visual_mass
    return self.actor(actor_input)

  def evaluate(self, critic_observations: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    proprio, depth_features = self._features(critic_observations, critic=True)
    if self.recurrent_depth or self.teacher_depth_encoder:
      visual_feature = depth_features
      return self.critic(torch.cat((proprio, visual_feature), dim=-1))
    if self.blind_mode:
      visual_feature = torch.zeros(
        (critic_observations.shape[0], self.depth_latent_size),
        device=critic_observations.device,
        dtype=critic_observations.dtype,
      )
    else:
      visual_feature, _, _ = self._attend(proprio, depth_features, critic=True)
    return self.critic(torch.cat((proprio, visual_feature), dim=-1))

  @property
  def action_mean(self) -> torch.Tensor:
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    return self.distribution.entropy().sum(dim=-1)

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    return self.distribution.log_prob(actions).sum(dim=-1)

  def reset(self, dones: torch.Tensor | None = None) -> None:
    return None


class HybridActionLabelRollout(ActionLabelRollout):
  class Transition(ActionLabelRollout.Transition):
    def __init__(self, *args: Any, **kwargs: Any):
      super().__init__(*args, **kwargs)
      self.blind_action_labels = None
      self.depth_action_labels = None
      self.depth_route_labels = None
      self.terrain_group_labels = None
      self.student_action_mask = None

  def __init__(self, *args: Any, temporal_horizon: int = 4, **kwargs: Any):
    super().__init__(*args, **kwargs)
    if temporal_horizon <= 0:
      raise ValueError("temporal_horizon must be positive.")
    self.temporal_horizon = temporal_horizon
    self.blind_action_labels = torch.zeros_like(self.actions)
    self.depth_action_labels = torch.zeros_like(self.actions)
    self.depth_route_labels = torch.zeros(self.actions.shape[:-1] + (1,), device=self.device)
    self.terrain_group_labels = torch.zeros(
      self.actions.shape[:-1] + (1,), device=self.device, dtype=torch.long
    )
    self.student_action_mask = torch.ones(self.actions.shape[:-1] + (1,), device=self.device, dtype=torch.bool)
    history_shape = (self.num_transitions_per_env, self.num_envs, temporal_horizon, *self.actions_shape)
    self.previous_student_action_means = torch.zeros(history_shape, device=self.device)
    self.previous_depth_action_labels = torch.zeros(history_shape, device=self.device)
    self.previous_action_valid = torch.zeros(
      self.num_transitions_per_env, self.num_envs, temporal_horizon, 1,
      device=self.device, dtype=torch.bool
    )
    self._student_action_history = torch.zeros(
      self.num_envs, temporal_horizon, *self.actions_shape, device=self.device
    )
    self._depth_action_history = torch.zeros_like(self._student_action_history)
    self._action_history_valid = torch.zeros(
      self.num_envs, temporal_horizon, 1, device=self.device, dtype=torch.bool
    )

  def expand_buffer_once(self):
    expand_size = super().expand_buffer_once()
    self.blind_action_labels = torch.cat((self.blind_action_labels, torch.zeros(expand_size, self.num_envs, *self.actions_shape, device=self.device)), dim=0).contiguous()
    self.depth_action_labels = torch.cat((self.depth_action_labels, torch.zeros(expand_size, self.num_envs, *self.actions_shape, device=self.device)), dim=0).contiguous()
    self.depth_route_labels = torch.cat((self.depth_route_labels, torch.zeros(expand_size, self.num_envs, 1, device=self.device)), dim=0).contiguous()
    self.terrain_group_labels = torch.cat(
      (
        self.terrain_group_labels,
        torch.zeros(expand_size, self.num_envs, 1, device=self.device, dtype=torch.long),
      ),
      dim=0,
    ).contiguous()
    self.student_action_mask = torch.cat(
      (self.student_action_mask, torch.ones(expand_size, self.num_envs, 1, device=self.device, dtype=torch.bool)),
      dim=0,
    ).contiguous()
    self.previous_student_action_means = torch.cat(
      (self.previous_student_action_means, torch.zeros(expand_size, self.num_envs, self.temporal_horizon, *self.actions_shape, device=self.device)),
      dim=0,
    ).contiguous()
    self.previous_depth_action_labels = torch.cat(
      (self.previous_depth_action_labels, torch.zeros(expand_size, self.num_envs, self.temporal_horizon, *self.actions_shape, device=self.device)),
      dim=0,
    ).contiguous()
    self.previous_action_valid = torch.cat(
      (self.previous_action_valid, torch.zeros(expand_size, self.num_envs, self.temporal_horizon, 1, device=self.device, dtype=torch.bool)),
      dim=0,
    ).contiguous()
    return expand_size

  def add_transitions(self, transition: Transition):
    self.previous_student_action_means[self.step] = self._student_action_history
    self.previous_depth_action_labels[self.step] = self._depth_action_history
    self.previous_action_valid[self.step] = self._action_history_valid
    self.blind_action_labels[self.step] = transition.blind_action_labels
    self.depth_action_labels[self.step] = transition.depth_action_labels
    self.depth_route_labels[self.step] = transition.depth_route_labels
    self.terrain_group_labels[self.step] = transition.terrain_group_labels
    self.student_action_mask[self.step] = transition.student_action_mask
    result = super().add_transitions(transition)
    self._student_action_history = torch.roll(self._student_action_history, -1, dims=1)
    self._depth_action_history = torch.roll(self._depth_action_history, -1, dims=1)
    self._action_history_valid = torch.roll(self._action_history_valid, -1, dims=1)
    self._student_action_history[:, -1] = transition.action_mean
    self._depth_action_history[:, -1] = transition.depth_action_labels
    self._action_history_valid[:, -1] = ~transition.dones.bool().reshape(-1, 1)
    done_mask = transition.dones.bool().reshape(-1)
    if done_mask.any():
      self._action_history_valid[done_mask] = False
    return result

  def untie_buffer_loop(self):
    self.blind_action_labels = self.swap_from_cursor(self.blind_action_labels)
    self.depth_action_labels = self.swap_from_cursor(self.depth_action_labels)
    self.depth_route_labels = self.swap_from_cursor(self.depth_route_labels)
    self.terrain_group_labels = self.swap_from_cursor(self.terrain_group_labels)
    self.student_action_mask = self.swap_from_cursor(self.student_action_mask)
    self.previous_student_action_means = self.swap_from_cursor(self.previous_student_action_means)
    self.previous_depth_action_labels = self.swap_from_cursor(self.previous_depth_action_labels)
    self.previous_action_valid = self.swap_from_cursor(self.previous_action_valid)
    return super().untie_buffer_loop()

  def get_minibatch_from_selection(self, T_select, B_select, padded_B_slice=None, prev_done_mask=None):
    minibatch = super().get_minibatch_from_selection(T_select, B_select, padded_B_slice, prev_done_mask)
    return minibatch._replace(
      action_labels=(
        self.blind_action_labels[T_select, B_select],
        self.depth_action_labels[T_select, B_select],
        self.depth_route_labels[T_select, B_select],
        self.terrain_group_labels[T_select, B_select],
        self.student_action_mask[T_select, B_select],
        self.previous_student_action_means[T_select, B_select],
        self.previous_depth_action_labels[T_select, B_select],
        self.previous_action_valid[T_select, B_select],
      )
    )

  def compute_returns(self, last_values, gamma, lam):
    super().compute_returns(last_values, gamma, lam)
    student = self.student_action_mask.squeeze(-1)
    if student.all():
      return
    advantages = self.returns - self.values
    selected = advantages[student]
    self.advantages.zero_()
    if selected.numel() > 0:
      self.advantages[student] = (selected - selected.mean()) / (selected.std(unbiased=False) + 1e-8)


class HybridTeacherPPO(PPO):
  def __init__(
    self,
    *args: Any,
    blind_teacher_checkpoint: str,
    depth_teacher_checkpoint: str,
    blind_teacher_policy: dict[str, Any],
    depth_teacher_policy: dict[str, Any],
    blind_teacher_obs_format: dict[str, dict[str, tuple[int, ...]]],
    depth_teacher_obs_format: dict[str, dict[str, tuple[int, ...]]],
    distillation_loss_coef: float = 1.0,
    blind_distillation_coef: float = 0.5,
    depth_distillation_coef: float = 0.5,
    blind_distillation_final_coef: float | None = None,
    depth_distillation_final_coef: float | None = None,
    distillation_decay_start_iteration: int = 0,
    distillation_decay_end_iteration: int = 0,
    attention_off_coef: float = 0.1,
    attention_on_coef: float = 0.1,
    attention_sparsity_coef: float = 0.01,
    attention_min_visual_mass: float = 0.2,
    disagreement_action_dim: int = 15,
    disagreement_start_ratio: float = 0.5,
    disagreement_full_ratio: float = 2.0,
    disagreement_ema_decay: float = 0.99,
    critical_importance_max: float = 4.0,
    terrain_balanced_distillation: bool = True,
    depth_teacher_episode_fraction: float = 0.0,
    temporal_distillation_coef: float = 0.1,
    temporal_distillation_horizon: int = 4,
    dagger_replay_capacity: int = 8192,
    dagger_replay_samples_per_iteration: int = 1024,
    dagger_replay_batch_fraction: float = 0.10,
    dagger_replay_loss_coef: float = 0.10,
    command_curriculum_name: str = "base_velocity",
    command_curriculum_start_iteration: int = 0,
    command_curriculum_end_iteration: int = 0,
    command_curriculum_initial_ranges: dict[str, dict[str, tuple[float, float]]] | None = None,
    command_curriculum_final_ranges: dict[str, dict[str, tuple[float, float]]] | None = None,
    student_initialization_checkpoint: str | None = None,
    transfer_blind_policy: bool = True,
    transfer_depth_encoder: bool = True,
    student_normalization_checkpoint: str | None = None,
    convert_depth_action_scale: bool = False,
    **kwargs: Any,
  ):
    super().__init__(*args, **kwargs)
    self.convert_depth_action_scale = convert_depth_action_scale
    self.depth_to_student_scale = None
    self.depth_to_student_bias = None
    self.distillation_loss_coef = distillation_loss_coef
    self.blind_distillation_coef = blind_distillation_coef
    self.depth_distillation_coef = depth_distillation_coef
    self.blind_distillation_final_coef = (
      blind_distillation_coef
      if blind_distillation_final_coef is None
      else blind_distillation_final_coef
    )
    self.depth_distillation_final_coef = (
      depth_distillation_coef
      if depth_distillation_final_coef is None
      else depth_distillation_final_coef
    )
    self.distillation_decay_start_iteration = distillation_decay_start_iteration
    self.distillation_decay_end_iteration = distillation_decay_end_iteration
    self.attention_off_coef = attention_off_coef
    self.attention_on_coef = attention_on_coef
    self.attention_sparsity_coef = attention_sparsity_coef
    self.attention_min_visual_mass = attention_min_visual_mass
    self.disagreement_action_dim = disagreement_action_dim
    self.disagreement_start_ratio = disagreement_start_ratio
    self.disagreement_full_ratio = disagreement_full_ratio
    self.disagreement_ema_decay = disagreement_ema_decay
    self.critical_importance_max = critical_importance_max
    self.terrain_balanced_distillation = terrain_balanced_distillation
    if not 0.0 <= depth_teacher_episode_fraction <= 1.0:
      raise ValueError("depth_teacher_episode_fraction must be in [0, 1].")
    self.depth_teacher_episode_fraction = depth_teacher_episode_fraction
    if temporal_distillation_coef < 0.0:
      raise ValueError("temporal_distillation_coef must be non-negative.")
    self.temporal_distillation_coef = temporal_distillation_coef
    self.temporal_distillation_horizon = temporal_distillation_horizon
    if dagger_replay_capacity < 0 or dagger_replay_samples_per_iteration < 0:
      raise ValueError("DAgger replay capacity and samples per iteration must be non-negative.")
    if not 0.0 <= dagger_replay_batch_fraction <= 1.0 or dagger_replay_loss_coef < 0.0:
      raise ValueError("DAgger replay batch fraction must be in [0, 1] and loss coefficient non-negative.")
    self.dagger_replay_capacity = dagger_replay_capacity
    self.dagger_replay_samples_per_iteration = dagger_replay_samples_per_iteration
    self.dagger_replay_batch_fraction = dagger_replay_batch_fraction
    self.dagger_replay_loss_coef = dagger_replay_loss_coef
    self._dagger_replay_observations = None
    self._dagger_replay_actions = None
    self._dagger_replay_size = 0
    self._dagger_replay_cursor = 0
    self._teacher_episode_mask = None
    self.clean_teacher_observations = None
    self.command_curriculum_name = command_curriculum_name
    self.command_curriculum_start_iteration = command_curriculum_start_iteration
    self.command_curriculum_end_iteration = command_curriculum_end_iteration
    self.command_curriculum_initial_ranges = command_curriculum_initial_ranges or {}
    self.command_curriculum_final_ranges = command_curriculum_final_ranges or {}
    if disagreement_action_dim <= 0 or disagreement_action_dim > self.actor_critic.num_actions:
      raise ValueError(
        f"disagreement_action_dim must be in [1, {self.actor_critic.num_actions}], "
        f"got {disagreement_action_dim}."
      )
    if disagreement_start_ratio < 0.0 or disagreement_full_ratio <= disagreement_start_ratio:
      raise ValueError("disagreement_full_ratio must be greater than disagreement_start_ratio >= 0.")
    if not 0.0 <= disagreement_ema_decay < 1.0:
      raise ValueError("disagreement_ema_decay must be in [0, 1).")
    if distillation_decay_end_iteration < distillation_decay_start_iteration:
      raise ValueError("distillation_decay_end_iteration must not precede its start iteration.")
    if command_curriculum_end_iteration < command_curriculum_start_iteration:
      raise ValueError("command curriculum end iteration must not precede its start iteration.")
    if self.command_curriculum_initial_ranges.keys() != self.command_curriculum_final_ranges.keys():
      raise ValueError("command curriculum initial and final terrain names must match.")
    if critical_importance_max < 1.0:
      raise ValueError("critical_importance_max must be at least 1.0.")
    self.blind_teacher, self.blind_normalizer = self._load_teacher(
      blind_teacher_checkpoint, blind_teacher_policy, blind_teacher_obs_format
    )
    self.depth_teacher, self.depth_normalizer = self._load_teacher(
      depth_teacher_checkpoint, depth_teacher_policy, depth_teacher_obs_format
    )
    if student_initialization_checkpoint:
      path = _resolve_checkpoint_path(student_initialization_checkpoint)
      state = torch.load(path, map_location="cpu")
      checkpoint_state = state["model_state_dict"]
      if getattr(self.actor_critic, "teacher_depth_encoder", False):
        student = self.actor_critic
        if transfer_blind_policy and student.native_amp_actor:
          actor_state = {
            key[len("actor."):]: value for key, value in checkpoint_state.items() if key.startswith("actor.")
          }
          if actor_state["0.weight"].shape[1] == student.policy_proprio_dim:
            actor_state["0.weight"] = F.pad(actor_state["0.weight"], (0, student.depth_latent_size))
            student.actor.load_state_dict(actor_state, strict=True)
            print("[INFO] Native AMP blind actor transferred; critic starts from random weights.")
          elif actor_state["0.weight"].shape == student.actor[0].weight.shape:
            student.actor.load_state_dict(actor_state, strict=True)
            critic_state = {
              key[len("critic."):]: value for key, value in checkpoint_state.items() if key.startswith("critic.")
            }
            student.critic.load_state_dict(critic_state, strict=True)
            print("[INFO] Existing native AMP hybrid actor and critic transferred.")
          else:
            raise ValueError(
              "Native AMP initialization actor input is incompatible with the student. "
              f"Checkpoint shape={tuple(actor_state['0.weight'].shape)}, "
              f"student shape={tuple(student.actor[0].weight.shape)}."
            )
        elif transfer_blind_policy:
          for name in ("actor", "critic"):
            prefix = name + "."
            getattr(student, name).load_state_dict(
              {key[len(prefix):]: value for key, value in checkpoint_state.items() if key.startswith(prefix)},
              strict=True,
            )
        with torch.no_grad():
          # Match exploration and visual-column initialization across transfer ablations.
          student.std.copy_(checkpoint_state["std"])
          if student.native_amp_actor:
            nn.init.zeros_(student.actor[0].weight[:, student.policy_proprio_dim:])
          else:
            nn.init.normal_(student.actor[0].weight[:, student.policy_proprio_dim:], std=1.0e-4)
          nn.init.normal_(student.critic[0].weight[:, student.critic_proprio_dim:], std=1.0e-4)
        transfer_scope = "actor" if student.native_amp_actor else "actor/critic"
        print(f"[INFO] Blind {transfer_scope} transfer: {transfer_blind_policy}; shared initial exploration std.")
      elif getattr(self.actor_critic, "recurrent_depth", False):
        current_state = self.actor_critic.state_dict()
        compatible_state = {
          name: value for name, value in checkpoint_state.items()
          if name in current_state and current_state[name].shape == value.shape
        }
        self.actor_critic.load_state_dict(compatible_state, strict=False)
        for name in ("actor.0.weight", "critic.0.weight"):
          if name not in compatible_state:
            raise ValueError(f"Blind checkpoint is incompatible with recurrent student: {name}")
        print(f"[INFO] Recurrent student loaded {len(compatible_state)}/{len(current_state)} compatible tensors from blind checkpoint.")
      else:
        self.actor_critic.load_state_dict(checkpoint_state, strict=True)
        nn.init.normal_(self.actor_critic.policy_value.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.actor_critic.policy_value.bias)
        nn.init.normal_(self.actor_critic.critic_value.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.actor_critic.critic_value.bias)
      if not getattr(self.actor_critic, "teacher_depth_encoder", False) or transfer_blind_policy:
        print(f"[INFO] Initialized hybrid student from blind checkpoint: {path}")
      else:
        print(f"[INFO] Kept random actor/critic; copied initial exploration std only from: {path}")
    if getattr(self.actor_critic, "teacher_depth_encoder", False):
      student = self.actor_critic
      if transfer_blind_policy and not student_initialization_checkpoint:
        raise ValueError("Blind policy transfer requires student_initialization_checkpoint.")
      if transfer_depth_encoder:
        student.depth_encoder.load_state_dict(
          self.depth_teacher.encoders._parallel_blocks["depth_encoder"].state_dict(), strict=True
        )
        student.critic_depth_encoder.load_state_dict(
          self.depth_teacher.critic_encoders._parallel_blocks["depth_encoder"].state_dict(), strict=True
        )
      print(f"[INFO] Depth actor/critic encoder transfer: {transfer_depth_encoder}.")
    self._student_segments = None
    self.student_policy_normalizer = None
    self._disagreement_ema = torch.zeros(
      len(_TERRAIN_GROUP_NAMES), device=self.device, dtype=torch.float32
    )
    self._disagreement_ema_initialized = torch.zeros(
      len(_TERRAIN_GROUP_NAMES), device=self.device, dtype=torch.bool
    )

  def _distillation_coefs(self) -> tuple[float, float]:
    duration = self.distillation_decay_end_iteration - self.distillation_decay_start_iteration
    if duration <= 0:
      progress = float(self.current_learning_iteration >= self.distillation_decay_end_iteration)
    else:
      progress = (
        (self.current_learning_iteration - self.distillation_decay_start_iteration) / duration
      )
      progress = min(max(progress, 0.0), 1.0)
    blind_coef = self.blind_distillation_coef + progress * (
      self.blind_distillation_final_coef - self.blind_distillation_coef
    )
    depth_coef = self.depth_distillation_coef + progress * (
      self.depth_distillation_final_coef - self.depth_distillation_coef
    )
    return blind_coef, depth_coef

  def _ensure_disagreement_ema(self, disagreement: torch.Tensor) -> None:
    if not hasattr(self, "_disagreement_ema"):
      self._disagreement_ema = torch.zeros(
        len(_TERRAIN_GROUP_NAMES), device=disagreement.device, dtype=disagreement.dtype
      )
      self._disagreement_ema_initialized = torch.zeros(
        len(_TERRAIN_GROUP_NAMES), device=disagreement.device, dtype=torch.bool
      )

  def _update_command_curriculum(self, learning_iteration: int) -> dict[str, float]:
    duration = self.command_curriculum_end_iteration - self.command_curriculum_start_iteration
    if duration <= 0:
      progress = float(learning_iteration >= self.command_curriculum_end_iteration)
    else:
      progress = (
        (learning_iteration - self.command_curriculum_start_iteration) / duration
      )
      progress = min(max(progress, 0.0), 1.0)

    env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
    command = env.command_manager.get_term(self.command_curriculum_name)
    metrics = {"hybrid_command_curriculum_progress": progress}
    range_tensors = {
      "lin_vel_x": command.random_lin_vel_x_range,
      "lin_vel_y": command.random_lin_vel_y_range,
      "ang_vel_z": command.random_ang_vel_z_range,
    }
    for terrain_name, initial_ranges in self.command_curriculum_initial_ranges.items():
      terrain_mask = command.terrain_name_indices[terrain_name]
      final_ranges = self.command_curriculum_final_ranges[terrain_name]
      for range_name, range_tensor in range_tensors.items():
        initial = initial_ranges[range_name]
        final = final_ranges[range_name]
        lower = initial[0] + progress * (final[0] - initial[0])
        upper = initial[1] + progress * (final[1] - initial[1])
        range_tensor[terrain_mask, 0] = lower
        range_tensor[terrain_mask, 1] = upper
        command.cfg.random_velocity_ranges[terrain_name][range_name] = (lower, upper)
        metrics[f"hybrid_command_{terrain_name}_{range_name}_min"] = lower
        metrics[f"hybrid_command_{terrain_name}_{range_name}_max"] = upper
    return metrics

  def _load_teacher(self, checkpoint: str, policy_cfg: dict[str, Any], obs_format: dict[str, dict[str, tuple[int, ...]]]):
    path = _resolve_checkpoint_path(checkpoint)
    if not path.is_file():
      raise FileNotFoundError(f"Teacher checkpoint does not exist: {path}")
    cfg = copy.deepcopy(policy_cfg)
    class_name = cfg.pop("class_name", "ActorCritic")
    teacher = modules.build_actor_critic(class_name, cfg, obs_format, 29, 1).to(self.device)
    state = torch.load(path, map_location="cpu")
    teacher.load_state_dict(state["model_state_dict"])
    teacher.eval()
    for parameter in teacher.parameters():
      parameter.requires_grad_(False)
    normalizer = None
    if "policy_normalizer_state_dict" in state:
      normalizer_cfg_path = path.parent / "params" / "agent.yaml"
      with normalizer_cfg_path.open() as file:
        agent_cfg = yaml.safe_load(file)
      normalizer_cfg = copy.deepcopy(agent_cfg.get("normalizers", {}).get("policy", {}))
      class_name = normalizer_cfg.pop("class_name", None)
      if class_name is not None:
        normalizer = modules.build_normalizer(get_subobs_size(obs_format["policy"]), class_name, normalizer_cfg).to(self.device)
        normalizer.load_state_dict(state["policy_normalizer_state_dict"])
        normalizer.eval()
    return teacher, normalizer

  def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
    self.transition = HybridActionLabelRollout.Transition()
    self._student_segments = obs_format["policy"]
    obs_size = get_subobs_size(obs_format["policy"])
    critic_obs_size = get_subobs_size(obs_format.get("critic")) if "critic" in obs_format else None
    self.storage = HybridActionLabelRollout(
      num_envs,
      num_transitions_per_env,
      [obs_size],
      [critic_obs_size],
      [num_actions],
      num_rewards=num_rewards,
      device=self.device,
      temporal_horizon=self.temporal_distillation_horizon,
    )

  @torch.no_grad()
  def _append_dagger_replay(self) -> None:
    if self.dagger_replay_capacity == 0 or self.dagger_replay_samples_per_iteration == 0:
      return
    storage = self.storage
    eligible = (storage.depth_route_labels > 0.5) & storage.student_action_mask
    indices = eligible.squeeze(-1).flatten().nonzero(as_tuple=False).flatten()
    if indices.numel() == 0:
      return
    count = min(indices.numel(), self.dagger_replay_samples_per_iteration, self.dagger_replay_capacity)
    indices = indices[torch.randperm(indices.numel(), device=indices.device)[:count]]
    observations = storage.observations.flatten(0, 1)[indices].detach().to("cpu")
    actions = storage.depth_action_labels.flatten(0, 1)[indices].detach().to("cpu")
    if self._dagger_replay_observations is None:
      self._dagger_replay_observations = torch.empty(
        (self.dagger_replay_capacity, observations.shape[-1]), dtype=observations.dtype
      )
      self._dagger_replay_actions = torch.empty(
        (self.dagger_replay_capacity, actions.shape[-1]), dtype=actions.dtype
      )
    end = self._dagger_replay_cursor + count
    first = min(count, self.dagger_replay_capacity - self._dagger_replay_cursor)
    self._dagger_replay_observations[self._dagger_replay_cursor:self._dagger_replay_cursor + first] = observations[:first]
    self._dagger_replay_actions[self._dagger_replay_cursor:self._dagger_replay_cursor + first] = actions[:first]
    if end > self.dagger_replay_capacity:
      remainder = end - self.dagger_replay_capacity
      self._dagger_replay_observations[:remainder] = observations[first:]
      self._dagger_replay_actions[:remainder] = actions[first:]
    self._dagger_replay_cursor = end % self.dagger_replay_capacity
    self._dagger_replay_size = min(self.dagger_replay_capacity, self._dagger_replay_size + count)

  def _blind_observation(self, observations: torch.Tensor) -> torch.Tensor:
    offsets = {}
    start = 0
    for name, shape in self._student_segments.items():
      size = get_subobs_size({name: shape})
      offsets[name] = (start, size)
      start += size
    blind_names = list(self.blind_teacher.obs_segments)
    chunks = []
    for name in blind_names:
      if name not in offsets:
        raise ValueError(f"Blind teacher term `{name}` is missing from student observations.")
      start, size = offsets[name]
      expected = get_subobs_size({name: self.blind_teacher.obs_segments[name]})
      if size < expected:
        raise ValueError(f"Student term `{name}` is smaller than blind teacher input.")
      chunks.append(observations[:, start + size - expected : start + size])
    if len(chunks) != len(blind_names):
      raise ValueError(f"Blind teacher observation terms do not match student terms: {blind_names}")
    return torch.cat(chunks, dim=-1)

  @torch.no_grad()
  def _teacher_actions(self, observations: torch.Tensor):
    teacher_observations = self.clean_teacher_observations
    if teacher_observations is None:
      teacher_observations = observations
    if self.student_policy_normalizer is not None:
      teacher_observations = self.student_policy_normalizer.inverse(observations)
    blind_obs = self._blind_observation(teacher_observations)
    if self.blind_normalizer is not None:
      blind_obs = self.blind_normalizer(blind_obs)
    depth_observations = teacher_observations
    if self.convert_depth_action_scale:
      depth_observations = teacher_observations.clone()
      # Each term stores its history contiguously in frame-major order.
      history = depth_observations[:, self.depth_action_history_slice].reshape(
        observations.shape[0], -1, self.actor_critic.num_actions
      )
      history.sub_(self.depth_to_student_bias).div_(self.depth_to_student_scale)
    if getattr(self.actor_critic, "native_amp_actor", False):
      depth_observations = get_subobs_by_components(
        depth_observations, list(self.depth_teacher.obs_segments), self._student_segments
      )
    depth_obs = (
      self.depth_normalizer(depth_observations)
      if self.depth_normalizer is not None
      else depth_observations
    )
    blind_action = self.blind_teacher.act_inference(blind_obs)
    depth_action = self.depth_teacher.act_inference(depth_obs)
    if self.convert_depth_action_scale:
      # All downstream labels, temporal targets and teacher-executed actions
      # now use the student's action units.
      depth_action = depth_action * self.depth_to_student_scale + self.depth_to_student_bias
    route = torch.zeros((observations.shape[0], 1), device=observations.device, dtype=observations.dtype)
    terrain_group = torch.zeros((observations.shape[0], 1), device=observations.device, dtype=torch.long)
    if hasattr(self, "env"):
      env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
      command = env.command_manager.get_term("base_velocity")
      for group_id, terrain_names in _TERRAIN_GROUP_TERRAINS.items():
        group_mask = torch.zeros(observations.shape[0], device=observations.device, dtype=torch.bool)
        for terrain_name in terrain_names:
          if terrain_name in command.terrain_name_indices:
            group_mask |= command.terrain_name_indices[terrain_name]
        route[group_mask, 0] = 1.0
        terrain_group[group_mask, 0] = group_id
      recovery_mask = getattr(env.termination_manager, "_recovery_env_mask", None)
      if recovery_mask is not None:
        route[recovery_mask, 0] = 0.0
        terrain_group[recovery_mask, 0] = 0
    return blind_action, depth_action, route, terrain_group

  def _teacher_disagreement(
    self, blind_action: torch.Tensor, depth_action: torch.Tensor
  ) -> torch.Tensor:
    action_delta = depth_action[:, : self.disagreement_action_dim] - blind_action[:, : self.disagreement_action_dim]
    return action_delta.pow(2).mean(dim=-1, keepdim=True).sqrt()

  def _adaptive_supervision(
    self,
    disagreement: torch.Tensor,
    route_label: torch.Tensor,
    terrain_group_label: torch.Tensor,
    *,
    update_ema: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    self._ensure_disagreement_ema(disagreement)
    criticality = torch.zeros_like(disagreement)
    importance = torch.ones_like(disagreement)
    group_ids = range(1, len(_TERRAIN_GROUP_NAMES)) if self.terrain_balanced_distillation else (0,)
    for group_id in group_ids:
      if self.terrain_balanced_distillation:
        group_mask = (terrain_group_label == group_id) & (route_label > 0.5)
      else:
        group_mask = route_label > 0.5
      if not torch.any(group_mask):
        continue
      detached_group = disagreement[group_mask].detach()
      group_median = detached_group.median().clamp_min(1.0e-6)
      if not self._disagreement_ema_initialized[group_id]:
        self._disagreement_ema[group_id] = group_median
        self._disagreement_ema_initialized[group_id] = True
      elif update_ema:
        self._disagreement_ema[group_id].mul_(self.disagreement_ema_decay).add_(
          group_median * (1.0 - self.disagreement_ema_decay)
        )
      baseline = self._disagreement_ema[group_id].clamp_min(1.0e-6)
      ratio = detached_group / baseline
      group_criticality = ((ratio - self.disagreement_start_ratio) / (
        self.disagreement_full_ratio - self.disagreement_start_ratio
      )).clamp(0.0, 1.0)
      criticality[group_mask] = group_criticality
      importance[group_mask] = 1.0 + (self.critical_importance_max - 1.0) * group_criticality
    return criticality, importance

  @staticmethod
  def _weighted_mean(values: torch.Tensor, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected_weights = weights * mask.to(weights.dtype)
    return (values * selected_weights).sum() / selected_weights.sum().clamp_min(1.0)

  def _terrain_balanced_mean(
    self,
    values: torch.Tensor,
    importance: torch.Tensor,
    route_label: torch.Tensor,
    terrain_group_label: torch.Tensor,
  ) -> torch.Tensor:
    if not self.terrain_balanced_distillation:
      return self._weighted_mean(values, importance, route_label > 0.5)
    group_losses = []
    for group_id in range(1, len(_TERRAIN_GROUP_NAMES)):
      group_mask = (terrain_group_label == group_id) & (route_label > 0.5)
      if torch.any(group_mask):
        group_losses.append(self._weighted_mean(values, importance, group_mask))
    if len(group_losses) == 0:
      return values.sum() * 0.0
    return torch.stack(group_losses).mean()

  @torch.no_grad()
  def teacher_diagnostics(
    self, observations: torch.Tensor, student_actions: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    blind_action, depth_action, route, terrain_group = self._teacher_actions(observations)
    disagreement = self._teacher_disagreement(blind_action, depth_action)
    criticality, importance = self._adaptive_supervision(disagreement, route, terrain_group)
    student_depth_error = (
      student_actions[:, : self.disagreement_action_dim] - depth_action[:, : self.disagreement_action_dim]
    ).pow(2).mean(dim=-1, keepdim=True).sqrt()
    return {
      "route": route,
      "terrain_group": terrain_group,
      "teacher_disagreement": disagreement,
      "student_depth_error": student_depth_error,
      "criticality": criticality,
      "importance": importance,
    }

  def act(self, obs, critic_obs):
    result = super().act(obs, critic_obs)
    blind_action, depth_action, route, terrain_group = self._teacher_actions(obs)
    if self._teacher_episode_mask is None:
      if self.depth_teacher_episode_fraction == 0.0:
        self._teacher_episode_mask = torch.zeros_like(route, dtype=torch.bool)
      else:
        self._teacher_episode_mask = (torch.rand_like(route) < self.depth_teacher_episode_fraction) & (route > 0.5)
    teacher_mask = self._teacher_episode_mask & (route > 0.5)
    self.transition.student_action_mask = ~teacher_mask
    self.transition.blind_action_labels = blind_action
    self.transition.depth_action_labels = depth_action
    self.transition.depth_route_labels = route
    self.transition.terrain_group_labels = terrain_group
    # Parent ActionLabelRollout keeps one compatibility label. The hybrid
    # losses use the two explicit labels above.
    self.transition.action_labels = depth_action
    if self.depth_teacher_episode_fraction == 0.0:
      return result
    return torch.where(teacher_mask, depth_action, result)

  def process_env_step(self, rewards, dones, infos, next_obs, next_critic_obs):
    super().process_env_step(rewards, dones, infos, next_obs, next_critic_obs)
    if self.depth_teacher_episode_fraction > 0.0 and self._teacher_episode_mask is not None:
      done_mask = dones.bool().reshape(-1, 1)
      if done_mask.any():
        self._teacher_episode_mask[done_mask] = (
          torch.rand(int(done_mask.sum()), device=self.device) < self.depth_teacher_episode_fraction
        )

  def compute_losses(self, minibatch):
    (
      blind_label,
      depth_label,
      route_label,
      terrain_group_label,
      student_mask,
      previous_student_action_means,
      previous_depth_action_labels,
      previous_action_valid,
    ) = minibatch.action_labels
    if student_mask.all():
      losses, inter_vars, stats = super().compute_losses(minibatch)
    elif student_mask.any():
      selected = student_mask.squeeze(-1)
      ppo_batch = minibatch._replace(**{
        name: getattr(minibatch, name)[selected]
        for name in (
          "obs", "critic_obs", "actions", "values", "advantages", "returns",
          "old_actions_log_prob", "old_mu", "old_sigma",
        )
      })
      losses, inter_vars, stats = super().compute_losses(ppo_batch)
    else:
      losses, inter_vars, stats = {}, {}, {}
    self.actor_critic.act(minibatch.obs)
    if not student_mask.any():
      zero = self.actor_critic.action_mean.sum() * 0.0
      losses.update(surrogate_loss=zero, value_loss=zero, entropy=zero)
    stats["hybrid_teacher_executed_fraction"] = (~student_mask).float().mean().detach()
    visual_mass = self.actor_critic.last_visual_mass
    action_mean = self.actor_critic.action_mean
    blind_per_sample = (action_mean - blind_label).pow(2).mean(dim=-1, keepdim=True)
    depth_per_sample = (action_mean - depth_label).pow(2).mean(dim=-1, keepdim=True)
    disagreement = self._teacher_disagreement(blind_label, depth_label)
    student_depth_error = (
      action_mean[:, : self.disagreement_action_dim] - depth_label[:, : self.disagreement_action_dim]
    ).pow(2).mean(dim=-1, keepdim=True).sqrt()
    criticality, importance = self._adaptive_supervision(
      disagreement, route_label, terrain_group_label, update_ema=True
    )
    blind_loss = (blind_per_sample * (1.0 - route_label)).sum() / (1.0 - route_label).sum().clamp_min(1.0)
    depth_loss = self._terrain_balanced_mean(
      depth_per_sample, importance, route_label, terrain_group_label
    )
    student_delta = action_mean.unsqueeze(1) - previous_student_action_means
    teacher_delta = depth_label.unsqueeze(1) - previous_depth_action_labels
    temporal_per_horizon = (student_delta - teacher_delta).pow(2).mean(dim=-1, keepdim=True)
    temporal_valid = previous_action_valid.to(temporal_per_horizon.dtype)
    temporal_per_sample = (
      (temporal_per_horizon * temporal_valid).sum(dim=1)
      / temporal_valid.sum(dim=1).clamp_min(1.0)
    )
    temporal_route_label = route_label * (temporal_valid.sum(dim=1) > 0).to(route_label.dtype)
    temporal_loss = self._terrain_balanced_mean(
      temporal_per_sample, importance, temporal_route_label, terrain_group_label
    )
    blind_count = (1.0 - route_label).sum().clamp_min(1.0)
    depth_count = route_label.sum().clamp_min(1.0)
    if visual_mass is not None:
      attention_off_loss = ((1.0 - route_label) * visual_mass).sum() / blind_count
      attention_target = self.attention_min_visual_mass * criticality
      attention_on_per_sample = F.relu(attention_target - visual_mass).pow(2)
      attention_on_loss = self._terrain_balanced_mean(
        attention_on_per_sample, importance, route_label, terrain_group_label
      )
      attention_sparsity_loss = (route_label * visual_mass).sum() / depth_count
    blind_coef, depth_coef = self._distillation_coefs()
    losses["hybrid_blind_distillation_loss"] = self.distillation_loss_coef * blind_coef * blind_loss
    losses["hybrid_depth_distillation_loss"] = self.distillation_loss_coef * depth_coef * depth_loss
    losses["hybrid_temporal_distillation_loss"] = (
      self.distillation_loss_coef * depth_coef * self.temporal_distillation_coef * temporal_loss
    )
    if visual_mass is not None:
      losses["hybrid_attention_off_loss"] = self.attention_off_coef * attention_off_loss
      losses["hybrid_attention_on_loss"] = self.attention_on_coef * attention_on_loss
      losses["hybrid_attention_sparsity_loss"] = self.attention_sparsity_coef * attention_sparsity_loss
    stats["hybrid_blind_distillation_coef"] = torch.tensor(blind_coef, device=self.device)
    stats["hybrid_depth_distillation_coef"] = torch.tensor(depth_coef, device=self.device)
    stats["hybrid_blind_sample_fraction"] = ((1.0 - route_label).mean()).detach()
    stats["hybrid_depth_sample_fraction"] = route_label.mean().detach()
    stats["hybrid_blind_action_error"] = (
      (blind_per_sample * (1.0 - route_label)).sum() / blind_count
    ).detach()
    stats["hybrid_depth_action_error"] = (
      (depth_per_sample * route_label).sum() / depth_count
    ).detach()
    stats["hybrid_temporal_distillation"] = temporal_loss.detach()
    if visual_mass is not None:
      stats["hybrid_visual_mass"] = visual_mass.detach().mean()
      stats["hybrid_visual_mass_blind"] = (
        ((1.0 - route_label) * visual_mass).sum() / blind_count
      ).detach()
      stats["hybrid_visual_mass_depth"] = (
        (route_label * visual_mass).sum() / depth_count
      ).detach()
    stats["hybrid_teacher_disagreement"] = (
      (route_label * disagreement).sum() / depth_count
    ).detach()
    stats["hybrid_student_depth_error"] = (
      (route_label * student_depth_error).sum() / depth_count
    ).detach()
    stats["hybrid_criticality"] = ((route_label * criticality).sum() / depth_count).detach()
    stats["hybrid_importance"] = ((route_label * importance).sum() / depth_count).detach()
    batch_count = route_label.numel()
    for group_id, group_name in enumerate(_TERRAIN_GROUP_NAMES[1:], start=1):
      group_mask = (terrain_group_label == group_id) & (route_label > 0.5)
      group_count = group_mask.sum().clamp_min(1)
      group_mask_float = group_mask.to(route_label.dtype)
      stats[f"hybrid_{group_name}_sample_fraction"] = group_mask_float.sum().detach() / batch_count
      stats[f"hybrid_{group_name}_teacher_disagreement"] = (
        (group_mask_float * disagreement).sum() / group_count
      ).detach()
      stats[f"hybrid_{group_name}_disagreement_ema"] = self._disagreement_ema[group_id].detach()
      stats[f"hybrid_{group_name}_disagreement_ratio"] = (
        (group_mask_float * disagreement).sum()
        / group_count
        / self._disagreement_ema[group_id].clamp_min(1.0e-6)
      ).detach()
      stats[f"hybrid_{group_name}_student_depth_error"] = (
        (group_mask_float * student_depth_error).sum() / group_count
      ).detach()
      stats[f"hybrid_{group_name}_action_error"] = (
        (group_mask_float * depth_per_sample).sum() / group_count
      ).detach()
      stats[f"hybrid_{group_name}_criticality"] = (
        (group_mask_float * criticality).sum() / group_count
      ).detach()
      stats[f"hybrid_{group_name}_importance"] = (
        (group_mask_float * importance).sum() / group_count
      ).detach()
      if visual_mass is not None:
        stats[f"hybrid_{group_name}_visual_mass"] = (
          (group_mask_float * visual_mass).sum() / group_count
        ).detach()
      stats[f"hybrid_{group_name}_depth_distillation"] = self._weighted_mean(
        depth_per_sample, importance, group_mask
      ).detach()
    if self._dagger_replay_size > 0 and self.dagger_replay_batch_fraction > 0.0:
      replay_count = min(
        self._dagger_replay_size,
        max(1, round(minibatch.obs.shape[0] * self.dagger_replay_batch_fraction)),
      )
      replay_indices = torch.randint(self._dagger_replay_size, (replay_count,))
      replay_obs = self._dagger_replay_observations[replay_indices].to(self.device)
      replay_actions = self._dagger_replay_actions[replay_indices].to(self.device)
      replay_prediction = self.actor_critic.act_inference(replay_obs)
      replay_loss = (replay_prediction - replay_actions).pow(2).mean()
      losses["hybrid_dagger_replay_loss"] = self.dagger_replay_loss_coef * replay_loss
      stats["hybrid_dagger_replay_size"] = torch.tensor(self._dagger_replay_size, device=self.device)
    return losses, inter_vars, stats

  def update(self, current_learning_iteration):
    command_metrics = self._update_command_curriculum(current_learning_iteration)
    self._append_dagger_replay()
    losses, stats = super().update(current_learning_iteration)
    for name, value in command_metrics.items():
      stats[name] = torch.tensor(value, device=self.device)
    return losses, stats

  def state_dict(self) -> dict[str, Any]:
    state = super().state_dict()
    state["hybrid_disagreement_ema"] = self._disagreement_ema
    state["hybrid_disagreement_ema_initialized"] = self._disagreement_ema_initialized
    return state

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    super().load_state_dict(state_dict)
    if "hybrid_disagreement_ema" in state_dict:
      self._disagreement_ema.copy_(state_dict["hybrid_disagreement_ema"].to(self.device))
    if "hybrid_disagreement_ema_initialized" in state_dict:
      self._disagreement_ema_initialized.copy_(
        state_dict["hybrid_disagreement_ema_initialized"].to(self.device)
      )


from .compact_runner import CompactOnPolicyRunner


class HybridTeacherStudentRunner(CompactOnPolicyRunner):
  """Runner shim that supplies teacher observation formats to HybridTeacherPPO."""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    cfg = copy.deepcopy(train_cfg)
    obs_format = env.get_obs_format()
    policy_terms = cfg["algorithm"]
    student_initialization_checkpoint = policy_terms.get("student_initialization_checkpoint")
    for checkpoint_key, policy_key in (
      ("blind_teacher_checkpoint", "blind_teacher_policy"),
      ("depth_teacher_checkpoint", "depth_teacher_policy"),
    ):
      checkpoint = _resolve_checkpoint_path(policy_terms[checkpoint_key])
      agent_yaml = checkpoint.parent / "params" / "agent.yaml"
      if not agent_yaml.is_file():
        raise FileNotFoundError(f"Teacher agent config does not exist: {agent_yaml}")
      with agent_yaml.open() as file:
        teacher_agent = yaml.safe_load(file)
      policy_terms[policy_key] = copy.deepcopy(teacher_agent["policy"])
    if cfg["policy"].get("teacher_depth_encoder", False):
      depth_config = policy_terms["depth_teacher_policy"]["encoder_configs"]["depth_encoder"]
      critic_depth_config = policy_terms["depth_teacher_policy"]["critic_encoder_configs"]["depth_encoder"]
      if depth_config != critic_depth_config:
        raise ValueError("Teacher encoder student requires matching actor/critic depth encoder configurations.")
      if depth_config["class_name"] != "Conv2dHeadModel" or depth_config["component_names"] != ["depth_image"]:
        raise ValueError("Teacher encoder student requires a Conv2dHeadModel for depth_image.")
      cfg["policy"]["depth_encoder_config"] = copy.deepcopy(depth_config)
      cfg["policy"]["depth_latent_size"] = depth_config["output_size"]
    blind_policy = policy_terms["blind_teacher_policy"]
    native_amp_actor = cfg["policy"].get("native_amp_actor", False)
    if native_amp_actor:
      policy_terms["blind_teacher_obs_format"] = {
        "policy": OrderedDict(amp_proprio=(384,)),
        # Critic is loaded to preserve the teacher checkpoint; only actor is queried.
        "critic": OrderedDict(blind_privileged=(864,)),
      }
    elif "HybridDepthStudent" in blind_policy.get("class_name", ""):
      policy_terms["blind_teacher_obs_format"] = copy.deepcopy(obs_format)
    else:
      policy_terms["blind_teacher_obs_format"] = {
        "policy": OrderedDict(
          (name, (int(dim[0] // 2), *dim[1:]))
          for name, dim in obs_format["policy"].items()
          if name != "depth_image"
        ),
        # The legacy blind teacher's critic is not evaluated during labeling.
        "critic": OrderedDict(
          [
            (name, (int(dim[0] // 2), *dim[1:]))
            for name, dim in obs_format["policy"].items()
            if name != "depth_image"
          ]
          + [("blind_privileged", (480,))]
        ),
      }
    policy_terms["depth_teacher_obs_format"] = copy.deepcopy(obs_format)
    if native_amp_actor:
      policy_terms["depth_teacher_obs_format"]["policy"].pop("amp_proprio")
    super().__init__(env, cfg, log_dir=log_dir, device=device)
    self.alg.env = env
    self.alg.student_policy_normalizer = self.normalizers.get("policy")
    if self.alg.convert_depth_action_scale:
      raw_env = env.unwrapped
      action = raw_env.action_manager.get_term("joint_pos")
      names = action.target_names
      student_scale = torch.as_tensor(action.scale, device=self.device).expand(env.num_envs, -1)[0]
      student_offset = torch.as_tensor(action.offset, device=self.device).expand(env.num_envs, -1)[0]
      for teacher_name in ("blind", "depth"):
        checkpoint = _resolve_checkpoint_path(policy_terms[f"{teacher_name}_teacher_checkpoint"])
        with (checkpoint.parent / "params" / "env.yaml").open() as file:
          saved_env = yaml.load(file, Loader=yaml.BaseLoader)
        saved_action = saved_env["actions"]["joint_pos"]
        if saved_action["actuator_names"] != list(action.cfg.actuator_names):
          raise ValueError("Teacher and student must use identical actuator selection/order.")
        if saved_action["clip"] != "null" or action.cfg.clip is not None:
          raise ValueError("Action scale conversion requires unclipped joint position actions.")
        indices, _, values = resolve_matching_names_values(
          {k: float(v) for k, v in saved_action["scale"].items()}, names
        )
        teacher_scale = torch.ones_like(student_scale)
        teacher_scale[indices] = torch.tensor(values, device=self.device)
        if saved_action["use_default_offset"] != "true" or not action.cfg.use_default_offset:
          raise ValueError("Action scale conversion requires default joint position offsets.")
        indices, _, values = resolve_matching_names_values(
          {k: float(v) for k, v in saved_env["scene"]["entities"]["robot"]["init_state"]["joint_pos"].items()}, names
        )
        teacher_offset = torch.zeros_like(student_offset)
        teacher_offset[indices] = torch.tensor(values, device=self.device)
        if torch.any(teacher_scale == 0) or torch.any(student_scale == 0):
          raise ValueError("Action scales must be nonzero.")
        if teacher_name == "blind":
          if not torch.allclose(student_scale, teacher_scale) or not torch.allclose(student_offset, teacher_offset):
            raise ValueError("BlindScale student must match the blind teacher's action scales and offsets.")
        else:
          self.alg.depth_to_student_scale = teacher_scale / student_scale
          self.alg.depth_to_student_bias = (teacher_offset - student_offset) / student_scale
      start = 0
      for name, shape in obs_format["policy"].items():
        size = get_subobs_size({name: shape})
        if name == "actions":
          self.alg.depth_action_history_slice = slice(start, start + size)
          break
        start += size
      else:
        raise ValueError("Depth action conversion requires an actions observation term.")
      print("[INFO] Depth action labels/execution and previous-action history use physical-target scale conversion.")
    normalization_checkpoint = policy_terms.get("student_normalization_checkpoint") or student_initialization_checkpoint
    if cfg["policy"].get("teacher_depth_encoder", False) and not normalization_checkpoint:
      raise ValueError("Teacher encoder student requires a fixed student_normalization_checkpoint.")
    if normalization_checkpoint:
      checkpoint = _resolve_checkpoint_path(normalization_checkpoint)
      state = torch.load(checkpoint, map_location=self.device, weights_only=True)
      for group_name, normalizer in self.normalizers.items():
        state_key = f"{group_name}_normalizer_state_dict"
        if state_key not in state:
          raise KeyError(f"Student initialization checkpoint is missing `{state_key}`: {checkpoint}")
        if native_amp_actor:
          if normalizer.until != 0:
            raise ValueError("Native AMP student requires fixed normalization (until=0).")
          depth_state = torch.load(
            _resolve_checkpoint_path(policy_terms["depth_teacher_checkpoint"]),
            map_location=self.device, weights_only=True,
          )[state_key]
          depth_size = get_subobs_size(policy_terms["depth_teacher_obs_format"][group_name])
          for key in ("_mean", "_var", "_std"):
            getattr(normalizer, key)[:, :depth_size].copy_(depth_state[key])
            if group_name == "policy":
              source = state[state_key][key]
              target = getattr(normalizer, key)[:, depth_size:]
              if source.shape[1] != target.shape[1]:
                source = source[:, -target.shape[1]:]
              target.copy_(source)
          source = "depth teacher prefix + native actor statistics" if group_name == "policy" else "depth teacher statistics"
          print(f"[INFO] Native AMP {group_name} normalization: {source}.")
          continue
        normalizer.load_state_dict(state[state_key])
        if cfg["policy"].get("teacher_depth_encoder", False):
          if normalizer.until != 0:
            raise ValueError("Teacher encoder student requires fixed observation normalization (until=0).")
          depth_state = torch.load(
            _resolve_checkpoint_path(policy_terms["depth_teacher_checkpoint"]),
            map_location=self.device, weights_only=True,
          )[state_key]
          segments = obs_format[group_name]
          offset = 0
          for component, shape in segments.items():
            size = get_subobs_size({component: shape})
            if component == "depth_image":
              depth_slice = slice(offset, offset + size)
              for key in ("_mean", "_var", "_std"):
                getattr(normalizer, key)[:, depth_slice].copy_(depth_state[key][:, depth_slice])
              break
            offset += size
      print(f"[INFO] Initialized hybrid student normalizers from: {checkpoint}")
      if cfg["policy"].get("teacher_depth_encoder", False) and not native_amp_actor:
        print("[INFO] Fixed normalizers use blind proprio statistics and depth teacher depth statistics.")

  def _set_clean_teacher_observations(self, observations):
    if observations is None:
      return
    normalizer = self.normalizers.get("policy")
    self.alg.clean_teacher_observations = (
      normalizer(observations) if normalizer is not None else observations
    )

  def rollout_step(self, obs, critic_obs):
    result = super().rollout_step(obs, critic_obs)
    _, _, _, _, infos = result
    self._set_clean_teacher_observations(infos["observations"].get("teacher_policy"))
    return result

  def learn(self, *args: Any, **kwargs: Any):
    get_observations = self.env.get_observations

    def get_normalized_observations():
      observations, extras = get_observations()
      self._set_clean_teacher_observations(extras["observations"].get("teacher_policy"))
      critic_observations = extras["observations"].get("critic")
      for group_name, normalizer in self.normalizers.items():
        if group_name == "policy":
          observations = normalizer(observations)
          extras["observations"]["policy"] = observations
        elif group_name == "critic" and critic_observations is not None:
          extras["observations"]["critic"] = normalizer(critic_observations)
      return observations, extras

    self.env.get_observations = get_normalized_observations
    try:
      return super().learn(*args, **kwargs)
    finally:
      self.env.get_observations = get_observations
