"""Pose-aligned recurrent visual belief for depth-based locomotion."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from instinct_rl.modules.actor_critic import ActorCritic
from instinct_rl.modules.actor_critic_recurrent import ActorCriticHiddenState
from instinct_rl.utils import unpad_trajectories


class PoseAlignedBeliefActorCritic(ActorCritic):
  """Lift depth to BEV, align prior memory by ego-motion, and update belief."""

  is_recurrent = True

  def __init__(
    self,
    obs_format: Mapping[str, Mapping[str, tuple[int, ...]]],
    num_actions: int,
    depth_packet_component_name: str = "depth_packet",
    delta_pose_component_name: str = "delta_pose",
    gravity_component_name: str = "projected_gravity",
    depth_image_shape: tuple[int, int] = (48, 64),
    memory_channels: int = 8,
    memory_height: int = 20,
    memory_width: int = 26,
    memory_x_range: tuple[float, float] = (-0.4, 2.1),
    memory_y_range: tuple[float, float] = (-1.0, 1.0),
    camera_fovy_deg: float = 70.9,
    camera_image_shape: tuple[int, int] | None = None,
    camera_crop: tuple[int, int, int, int] = (0, 0, 0, 0),
    depth_range: tuple[float, float] = (0.0, 2.0),
    proprio_embedding_size: int = 64,
    spatial_proprio_size: int = 16,
    belief_decay: float = 0.97,
    belief_temperature: float = 0.25,
    **kwargs,
  ):
    policy_segments = OrderedDict(obs_format["policy"])
    critic_segments = OrderedDict(obs_format.get("critic", obs_format["policy"]))
    depth_image_shape = tuple(depth_image_shape)
    camera_image_shape = None if camera_image_shape is None else tuple(camera_image_shape)
    camera_crop = tuple(camera_crop)
    memory_x_range = tuple(memory_x_range)
    memory_y_range = tuple(memory_y_range)
    depth_range = tuple(depth_range)
    for required_name in (depth_packet_component_name, delta_pose_component_name, gravity_component_name):
      if required_name not in policy_segments:
        raise KeyError(f"Missing required policy observation component: {required_name}")

    depth_height, depth_width = depth_image_shape
    depth_size = depth_height * depth_width
    packet_size = math.prod(policy_segments[depth_packet_component_name])
    if packet_size != depth_size + 14:
      raise ValueError(
        f"Expected depth packet size {depth_size + 14} for image {depth_image_shape}, got {packet_size}"
      )
    if math.prod(policy_segments[delta_pose_component_name]) != 3:
      raise ValueError("delta_pose must contain planar dx, dy, and dyaw")

    self._policy_segments = policy_segments
    self._critic_segments = critic_segments
    self._depth_packet_component_name = depth_packet_component_name
    self._delta_pose_component_name = delta_pose_component_name
    self._gravity_component_name = gravity_component_name
    self._depth_image_shape = depth_image_shape
    self._depth_size = depth_size
    self._memory_channels = memory_channels
    self._memory_height = memory_height
    self._memory_width = memory_width
    self._memory_cells = memory_height * memory_width
    self._memory_state_size = (memory_channels + 1) * self._memory_cells
    self._memory_x_range = memory_x_range
    self._memory_y_range = memory_y_range
    self._depth_range = depth_range
    self._camera_fovy_deg = camera_fovy_deg
    self._camera_image_shape = camera_image_shape or depth_image_shape
    self._camera_crop = camera_crop
    self._belief_decay = belief_decay
    self._belief_temperature = belief_temperature

    self._component_slices = self._build_component_slices(policy_segments)
    geometry_names = {depth_packet_component_name, delta_pose_component_name}
    proprio_names = [name for name in policy_segments if name not in geometry_names]
    self._proprio_names = tuple(proprio_names)
    proprio_size = sum(math.prod(policy_segments[name]) for name in proprio_names)
    actor_input_size = memory_channels * self._memory_cells + self._memory_cells + proprio_embedding_size

    head_obs_format = {
      "policy": OrderedDict([("belief_memory", (actor_input_size,))]),
      "critic": critic_segments,
    }
    super().__init__(obs_format=head_obs_format, num_actions=num_actions, **kwargs)

    self.depth_encoder = nn.Sequential(
      nn.Conv2d(1, 8, kernel_size=5, stride=2, padding=2),
      nn.ELU(),
      nn.Conv2d(8, memory_channels, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
    )
    self.height_fusion = nn.Sequential(
      nn.Conv2d(memory_channels + 1, memory_channels, kernel_size=1),
      nn.ELU(),
    )
    self.observation_predictor = nn.Conv2d(memory_channels, memory_channels, kernel_size=1)
    nn.init.dirac_(self.observation_predictor.weight)
    nn.init.zeros_(self.observation_predictor.bias)
    self.proprio_encoder = nn.Sequential(
      nn.Linear(proprio_size, 128),
      nn.ELU(),
      nn.Linear(128, proprio_embedding_size),
      nn.ELU(),
    )
    self.spatial_proprio_encoder = nn.Sequential(
      nn.Linear(proprio_size, spatial_proprio_size),
      nn.ELU(),
    )
    recurrent_input_channels = 2 * memory_channels + 2 + spatial_proprio_size
    self.update_gate = nn.Conv2d(recurrent_input_channels, memory_channels, kernel_size=3, padding=1)
    self.candidate_update = nn.Sequential(
      nn.Conv2d(recurrent_input_channels, memory_channels, kernel_size=3, padding=1),
      nn.Tanh(),
    )

    grid_x = torch.linspace(memory_x_range[0], memory_x_range[1], memory_width)
    grid_y = torch.linspace(memory_y_range[0], memory_y_range[1], memory_height)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    self.register_buffer("memory_grid_x", mesh_x)
    self.register_buffer("memory_grid_y", mesh_y)

    self._actor_hidden_state: torch.Tensor | None = None
    self._critic_hidden_state: torch.Tensor | None = None

  @staticmethod
  def _build_component_slices(
    segments: Mapping[str, tuple[int, ...]],
  ) -> dict[str, slice]:
    slices: dict[str, slice] = {}
    start = 0
    for name, shape in segments.items():
      size = math.prod(shape)
      slices[name] = slice(start, start + size)
      start += size
    return slices

  def _component(self, observations: torch.Tensor, name: str) -> torch.Tensor:
    return observations[..., self._component_slices[name]]

  def _proprioception(self, observations: torch.Tensor) -> torch.Tensor:
    return torch.cat([self._component(observations, name) for name in self._proprio_names], dim=-1)

  def _unpack_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    memory_size = self._memory_channels * self._memory_cells
    memory = state[:, :memory_size].reshape(
      -1, self._memory_channels, self._memory_height, self._memory_width
    )
    belief = state[:, memory_size:].reshape(-1, 1, self._memory_height, self._memory_width)
    return memory, belief

  def _pack_state(self, memory: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
    return torch.cat((memory.flatten(start_dim=1), belief.flatten(start_dim=1)), dim=-1)

  def _gravity_aligned_points(self, points_base: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
    up_axis = -F.normalize(gravity, dim=-1, eps=1.0e-6)
    forward = torch.zeros_like(up_axis)
    forward[:, 0] = 1.0
    forward_axis = forward - (forward * up_axis).sum(dim=-1, keepdim=True) * up_axis
    forward_axis = F.normalize(forward_axis, dim=-1, eps=1.0e-6)
    left_axis = torch.cross(up_axis, forward_axis, dim=-1)
    x = (points_base * forward_axis.unsqueeze(1)).sum(dim=-1)
    y = (points_base * left_axis.unsqueeze(1)).sum(dim=-1)
    z = (points_base * up_axis.unsqueeze(1)).sum(dim=-1)
    return torch.stack((x, y, z), dim=-1)

  def _lift_depth_to_bev(
    self,
    depth_normalized: torch.Tensor,
    gravity: torch.Tensor,
    camera_pose: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    image_features = self.depth_encoder(depth_normalized)
    feature_height, feature_width = image_features.shape[-2:]
    depth = F.interpolate(
      depth_normalized,
      size=(feature_height, feature_width),
      mode="bilinear",
      align_corners=True,
    )
    depth_min, depth_max = self._depth_range
    depth_m = depth_min + depth * (depth_max - depth_min)

    image_height, image_width = self._camera_image_shape
    crop_top, crop_bottom, crop_left, crop_right = self._camera_crop
    expected_height = image_height - crop_top - crop_bottom
    expected_width = image_width - crop_left - crop_right
    if (expected_height, expected_width) != self._depth_image_shape:
      raise ValueError(
        "camera_image_shape minus camera_crop must match the observed depth shape, got "
        f"{(expected_height, expected_width)} and {self._depth_image_shape}"
      )
    tan_v = math.tan(math.radians(self._camera_fovy_deg) / 2.0)
    focal_length = 0.5 * image_height / max(tan_v, 1.0e-8)
    pixel_v = torch.linspace(
      crop_top + 0.5,
      image_height - crop_bottom - 0.5,
      feature_height,
      device=depth.device,
      dtype=depth.dtype,
    )
    pixel_u = torch.linspace(
      crop_left + 0.5,
      image_width - crop_right - 0.5,
      feature_width,
      device=depth.device,
      dtype=depth.dtype,
    )
    grid_v, grid_u = torch.meshgrid(pixel_v, pixel_u, indexing="ij")
    image_x = (grid_u - image_width / 2.0) / focal_length
    image_y = (grid_v - image_height / 2.0) / focal_length
    forward = depth_m[:, 0]
    points_camera = torch.stack(
      (
        forward,
        -image_x.unsqueeze(0) * forward,
        -image_y.unsqueeze(0) * forward,
      ),
      dim=-1,
    )
    camera_position = camera_pose[:, :3]
    camera_quaternion = F.normalize(camera_pose[:, 3:], dim=-1, eps=1.0e-6)
    w, x, y, z = camera_quaternion.unbind(dim=-1)
    camera_rotation = torch.stack(
      (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
      ),
      dim=-1,
    ).reshape(-1, 3, 3)
    points_base = torch.bmm(
      points_camera.flatten(1, 2),
      camera_rotation.transpose(1, 2),
    ).reshape_as(points_camera)
    points_base = points_base + camera_position[:, None, None, :]
    points = self._gravity_aligned_points(points_base.flatten(1, 2), gravity)

    height = points[..., 2].reshape(-1, 1, feature_height, feature_width).clamp(-1.0, 1.0)
    image_features = self.height_fusion(torch.cat((image_features, height), dim=1))
    x = points[..., 0]
    y = points[..., 1]
    x_min, x_max = self._memory_x_range
    y_min, y_max = self._memory_y_range
    x_index = torch.round((x - x_min) * (self._memory_width - 1) / (x_max - x_min)).long()
    y_index = torch.round((y - y_min) * (self._memory_height - 1) / (y_max - y_min)).long()
    raw_depth = depth[:, 0].flatten(start_dim=1)
    valid = (
      (raw_depth > 1.0e-3)
      & (raw_depth < 0.995)
      & (x_index >= 0)
      & (x_index < self._memory_width)
      & (y_index >= 0)
      & (y_index < self._memory_height)
    )
    cell_index = (y_index * self._memory_width + x_index).clamp(0, self._memory_cells - 1)
    feature_flat = image_features.flatten(start_dim=2)
    valid_float = valid.unsqueeze(1).to(feature_flat.dtype)
    bev = feature_flat.new_zeros((feature_flat.shape[0], self._memory_channels, self._memory_cells))
    bev.scatter_add_(2, cell_index.unsqueeze(1).expand(-1, self._memory_channels, -1), feature_flat * valid_float)
    counts = feature_flat.new_zeros((feature_flat.shape[0], 1, self._memory_cells))
    counts.scatter_add_(2, cell_index.unsqueeze(1), valid_float)
    bev = bev / counts.clamp_min(1.0)
    observed = (counts > 0).to(bev.dtype)
    return (
      bev.reshape(-1, self._memory_channels, self._memory_height, self._memory_width),
      observed.reshape(-1, 1, self._memory_height, self._memory_width),
    )

  def _warp_prior(
    self,
    prior_memory: torch.Tensor,
    prior_belief: torch.Tensor,
    delta_pose: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    dx, dy, dyaw = delta_pose.unbind(dim=-1)
    cos_yaw = torch.cos(dyaw).view(-1, 1, 1)
    sin_yaw = torch.sin(dyaw).view(-1, 1, 1)
    x_current = self.memory_grid_x.unsqueeze(0)
    y_current = self.memory_grid_y.unsqueeze(0)
    x_previous = dx.view(-1, 1, 1) + cos_yaw * x_current - sin_yaw * y_current
    y_previous = dy.view(-1, 1, 1) + sin_yaw * x_current + cos_yaw * y_current
    x_min, x_max = self._memory_x_range
    y_min, y_max = self._memory_y_range
    sample_x = 2.0 * (x_previous - x_min) / (x_max - x_min) - 1.0
    sample_y = 2.0 * (y_previous - y_min) / (y_max - y_min) - 1.0
    sample_grid = torch.stack((sample_x, sample_y), dim=-1)
    warped_memory = F.grid_sample(
      prior_memory,
      sample_grid,
      mode="bilinear",
      padding_mode="zeros",
      align_corners=True,
    )
    warped_belief = F.grid_sample(
      prior_belief,
      sample_grid,
      mode="bilinear",
      padding_mode="zeros",
      align_corners=True,
    )
    return warped_memory, warped_belief

  def _spatial_update(
    self,
    prior_memory: torch.Tensor,
    prior_belief: torch.Tensor,
    observation_memory: torch.Tensor,
    observation_mask: torch.Tensor,
    proprioception: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    decayed_belief = prior_belief * self._belief_decay
    overlap = observation_mask * (decayed_belief > 0.05).to(observation_mask.dtype)
    predicted_observation = self.observation_predictor(prior_memory)
    residual = (observation_memory - predicted_observation).abs().mean(dim=1, keepdim=True)
    agreement = torch.exp(-residual / max(self._belief_temperature, 1.0e-6))
    agreement = overlap * agreement + (1.0 - overlap)

    spatial_proprio = self.spatial_proprio_encoder(proprioception)
    spatial_proprio = spatial_proprio[:, :, None, None].expand(
      -1, -1, self._memory_height, self._memory_width
    )
    recurrent_input = torch.cat(
      (prior_memory, observation_memory, decayed_belief, agreement, spatial_proprio), dim=1
    )
    learned_gate = torch.sigmoid(self.update_gate(recurrent_input))
    conflict_gate = (1.0 - agreement).expand_as(learned_gate)
    observation_gate = observation_mask * torch.maximum(learned_gate, conflict_gate)
    candidate = self.candidate_update(recurrent_input)
    updated_memory = prior_memory + observation_gate * (candidate - prior_memory)

    has_prior = (decayed_belief > 0.05).to(observation_mask.dtype)
    observed_belief = has_prior * agreement + (1.0 - has_prior)
    updated_belief = observation_mask * observed_belief + (1.0 - observation_mask) * decayed_belief
    return updated_memory, updated_belief.clamp(0.0, 1.0)

  def _step_memory(
    self,
    observations: torch.Tensor,
    state: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = observations.shape[0]
    if state is None:
      state = observations.new_zeros((batch_size, self._memory_state_size))
    prior_memory, prior_belief = self._unpack_state(state)
    depth_packet = self._component(observations, self._depth_packet_component_name).reshape(batch_size, -1)
    depth = depth_packet[:, : self._depth_size].reshape(batch_size, 1, *self._depth_image_shape)
    fresh = depth_packet[:, self._depth_size] > 0.5
    capture_to_current = depth_packet[:, self._depth_size + 1 : self._depth_size + 4]
    capture_gravity = depth_packet[:, self._depth_size + 4 : self._depth_size + 7]
    capture_camera_pose = depth_packet[:, self._depth_size + 7 : self._depth_size + 14]
    delta_pose = self._component(observations, self._delta_pose_component_name)
    proprioception = self._proprioception(observations)
    prior_memory, prior_belief = self._warp_prior(prior_memory, prior_belief, delta_pose)
    memory = prior_memory
    belief = prior_belief * self._belief_decay
    fresh_ids = fresh.nonzero(as_tuple=False).squeeze(-1)
    if fresh_ids.numel() > 0:
      observation_memory, observation_mask = self._lift_depth_to_bev(
        depth[fresh_ids],
        capture_gravity[fresh_ids],
        capture_camera_pose[fresh_ids],
      )
      observation_memory, observation_mask = self._warp_prior(
        observation_memory,
        observation_mask,
        capture_to_current[fresh_ids],
      )
      updated_memory, updated_belief = self._spatial_update(
        prior_memory[fresh_ids],
        prior_belief[fresh_ids],
        observation_memory,
        observation_mask,
        proprioception[fresh_ids],
      )
      memory = memory.index_copy(0, fresh_ids, updated_memory)
      belief = belief.index_copy(0, fresh_ids, updated_belief)
    proprio_latent = self.proprio_encoder(proprioception)
    actor_latent = torch.cat(
      ((memory * belief).flatten(start_dim=1), belief.flatten(start_dim=1), proprio_latent), dim=-1
    )
    return actor_latent, self._pack_state(memory, belief)

  def _actor_features(
    self,
    observations: torch.Tensor,
    masks: torch.Tensor | None = None,
    hidden_states: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if observations.ndim == 2:
      if hidden_states is None:
        state = None if self._actor_hidden_state is None else self._actor_hidden_state.squeeze(0)
      else:
        state = hidden_states.squeeze(0)
      actor_latent, next_state = self._step_memory(observations, state)
      if hidden_states is None:
        self._actor_hidden_state = next_state.detach().unsqueeze(0)
      return actor_latent

    if observations.ndim != 3 or hidden_states is None:
      raise ValueError("Sequence mode requires observations [T, B, D] and an initial hidden state")
    state = hidden_states.squeeze(0)
    outputs = []
    for step in range(observations.shape[0]):
      if masks is not None:
        state = state * masks[step].reshape(-1, 1).to(state.dtype)
      actor_latent, state = self._step_memory(observations[step], state)
      outputs.append(actor_latent)
    output = torch.stack(outputs, dim=0)
    return unpad_trajectories(output, masks) if masks is not None else output

  def act(
    self,
    observations: torch.Tensor,
    masks: torch.Tensor | None = None,
    hidden_states: torch.Tensor | None = None,
  ) -> torch.Tensor:
    return super().act(self._actor_features(observations, masks, hidden_states))

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    return super().act_inference(self._actor_features(observations))

  def evaluate(
    self,
    critic_observations: torch.Tensor,
    masks: torch.Tensor | None = None,
    hidden_states: torch.Tensor | None = None,
  ) -> torch.Tensor:
    del hidden_states
    if critic_observations.ndim == 2:
      if masks is None:
        self._critic_hidden_state = critic_observations.new_zeros((1, critic_observations.shape[0], 1))
      return super().evaluate(critic_observations)
    if critic_observations.ndim != 3:
      raise ValueError("Critic observations must have shape [B, D] or [T, B, D]")
    time, batch, features = critic_observations.shape
    values = super().evaluate(critic_observations.reshape(time * batch, features)).reshape(time, batch, -1)
    return unpad_trajectories(values, masks) if masks is not None else values

  def get_hidden_states(self) -> ActorCriticHiddenState:
    return ActorCriticHiddenState(self._actor_hidden_state, self._critic_hidden_state)

  def reset(self, dones: torch.Tensor | None = None) -> None:
    if dones is None:
      self._actor_hidden_state = None
      self._critic_hidden_state = None
      return
    done_mask = dones.to(dtype=torch.bool)
    if self._actor_hidden_state is not None:
      self._actor_hidden_state[:, done_mask] = 0.0
    if self._critic_hidden_state is not None:
      self._critic_hidden_state[:, done_mask] = 0.0

  @property
  def obs_segments(self) -> Mapping[str, tuple[int, ...]]:
    return self._policy_segments

  @property
  def critic_obs_segments(self) -> Mapping[str, tuple[int, ...]]:
    return self._critic_segments
