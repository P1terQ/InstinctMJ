from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
import unittest

import torch
from instinct_rl.algorithms.ppo import PPO
from mjlab.utils.lab_api import math as math_utils

from instinct_mj.envs.mdp.observations.body import base_delta_pose, planar_pose_delta
from instinct_mj.envs.mdp.observations.exteroception import pose_aligned_depth_packet
from instinct_mj.rl.pose_aligned_belief import PoseAlignedBeliefActorCritic


def _obs_format() -> dict[str, OrderedDict[str, tuple[int, ...]]]:
  return {
    "policy": OrderedDict(
      [
        ("projected_gravity", (3,)),
        ("joint_pos", (12,)),
        ("delta_pose", (3,)),
        ("depth_packet", (48 * 64 + 14,)),
      ]
    ),
    "critic": OrderedDict([("state", (32,))]),
  }


def _model() -> PoseAlignedBeliefActorCritic:
  return PoseAlignedBeliefActorCritic(
    _obs_format(),
    num_actions=12,
    actor_hidden_dims=(64, 32),
    critic_hidden_dims=(64, 32),
    memory_channels=4,
    memory_height=6,
    memory_width=8,
  )


def _observations(batch_size: int) -> torch.Tensor:
  observations = torch.zeros(batch_size, 3 + 12 + 3 + 48 * 64 + 14)
  observations[:, :3] = torch.tensor((0.0, 0.0, -1.0))
  packet_start = 3 + 12 + 3
  depth_size = 48 * 64
  observations[:, packet_start : packet_start + depth_size] = 0.5
  observations[:, packet_start + depth_size] = 1.0
  observations[:, packet_start + depth_size + 4 : packet_start + depth_size + 7] = torch.tensor(
    (0.0, 0.0, -1.0)
  )
  observations[:, packet_start + depth_size + 7 : packet_start + depth_size + 14] = torch.tensor(
    (0.25, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0)
  )
  return observations


class PoseAlignedBeliefTest(unittest.TestCase):
  def test_base_delta_pose_is_zero_on_first_observation_after_reset(self) -> None:
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    asset_data = SimpleNamespace(
      root_link_pos_w=torch.zeros(1, 3),
      root_link_quat_w=identity.clone(),
    )
    asset = SimpleNamespace(data=asset_data)
    env = SimpleNamespace(
      device="cpu",
      episode_length_buf=torch.zeros(1, dtype=torch.long),
      scene={"robot": asset},
    )
    cfg = SimpleNamespace(params={"asset_cfg": SimpleNamespace(name="robot")})
    term = base_delta_pose(cfg, env)
    asset_data.root_link_pos_w[:, 0] = 12.0

    first_delta = term(env)
    env.episode_length_buf[:] = 1
    asset_data.root_link_pos_w[:, 0] = 12.1
    next_delta = term(env)

    torch.testing.assert_close(first_delta, torch.zeros_like(first_delta))
    torch.testing.assert_close(next_delta, torch.tensor([[0.1, 0.0, 0.0]]), atol=1.0e-6, rtol=0.0)

  def test_planar_pose_delta_uses_previous_yaw_not_base_tilt(self) -> None:
    previous_rpy = torch.tensor([[0.4, -0.3, torch.pi / 2]])
    current_rpy = torch.tensor([[-0.2, 0.25, torch.pi / 2 + 0.2]])
    previous_quat = math_utils.quat_from_euler_xyz(*previous_rpy.unbind(dim=-1))
    current_quat = math_utils.quat_from_euler_xyz(*current_rpy.unbind(dim=-1))

    delta = planar_pose_delta(
      torch.tensor([[1.0, 2.0, 0.5]]),
      previous_quat,
      torch.tensor([[1.0, 3.0, 1.5]]),
      current_quat,
    )

    torch.testing.assert_close(delta, torch.tensor([[1.0, 0.0, 0.2]]), atol=1.0e-5, rtol=1.0e-5)

  def test_pose_warp_moves_prior_into_current_frame(self) -> None:
    model = _model()
    prior = torch.zeros(1, 4, 6, 8)
    belief = torch.zeros(1, 1, 6, 8)
    prior[:, :, 2, 5] = 1.0
    belief[:, :, 2, 5] = 1.0
    cell_width = 2.5 / 7.0

    warped, warped_belief = model._warp_prior(
      prior,
      belief,
      torch.tensor([[cell_width, 0.0, 0.0]]),
    )

    maximum = torch.argmax(warped_belief.flatten()).item()
    self.assertEqual(maximum, 2 * 8 + 4)
    self.assertGreater(warped[0, 0, 2, 4].item(), 0.99)

  def test_cropped_depth_uses_dynamic_camera_pose(self) -> None:
    obs_format = {
      "policy": OrderedDict(
        [
          ("projected_gravity", (3,)),
          ("joint_pos", (12,)),
          ("delta_pose", (3,)),
          ("depth_packet", (18 * 32 + 14,)),
        ]
      ),
      "critic": OrderedDict([("state", (32,))]),
    }
    model = PoseAlignedBeliefActorCritic(
      obs_format,
      num_actions=12,
      actor_hidden_dims=(64, 32),
      critic_hidden_dims=(64, 32),
      depth_image_shape=(18, 32),
      camera_image_shape=(36, 64),
      camera_crop=(18, 0, 16, 16),
      memory_channels=4,
      memory_height=6,
      memory_width=8,
    )
    observations = torch.zeros(2, 3 + 12 + 3 + 18 * 32 + 14)
    observations[:, :3] = torch.tensor((0.0, 0.0, -1.0))
    packet_start = 3 + 12 + 3
    depth_size = 18 * 32
    observations[:, packet_start : packet_start + depth_size] = 0.5
    observations[:, packet_start + depth_size] = 1.0
    observations[:, packet_start + depth_size + 4 : packet_start + depth_size + 7] = torch.tensor(
      (0.0, 0.0, -1.0)
    )
    observations[:, packet_start + depth_size + 7 : packet_start + depth_size + 14] = torch.tensor(
      (0.05, 0.0, 0.44, 1.0, 0.0, 0.0, 0.0)
    )

    actions = model.act(observations)

    self.assertEqual(actions.shape, (2, 12))
    self.assertEqual(model.get_hidden_states().actor.shape, (1, 2, 240))

  def test_stale_depth_only_warps_and_decays_memory(self) -> None:
    model = _model()
    observations = _observations(1)
    _, state = model._step_memory(observations, None)
    memory, belief = model._unpack_state(state)

    depth_size = 48 * 64
    packet_start = 3 + 12 + 3
    stale = observations.clone()
    stale[:, packet_start : packet_start + depth_size] = 0.9
    stale[:, packet_start + depth_size] = 0.0
    _, stale_state = model._step_memory(stale, state)
    stale_memory, stale_belief = model._unpack_state(stale_state)

    torch.testing.assert_close(stale_memory, memory)
    torch.testing.assert_close(stale_belief, belief * model._belief_decay)

  def test_depth_packet_delays_capture_geometry_with_image(self) -> None:
    class FakeScene(dict):
      def __init__(self, robot, camera):
        super().__init__(robot=robot, camera=camera)
        self.sensors = {"camera": camera}

    num_envs = 1
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    asset_data = SimpleNamespace(
      root_link_pos_w=torch.zeros(num_envs, 3),
      root_link_quat_w=identity.clone(),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
    )
    asset = SimpleNamespace(data=asset_data)
    camera_data = SimpleNamespace(
      output={"distance_to_image_plane_noised": torch.full((num_envs, 2, 2, 1), 0.2)},
      pos_w=torch.tensor([[0.25, 0.0, 0.05]]),
      quat_w_world=identity.clone(),
    )
    camera = SimpleNamespace(data=camera_data, refresh_mask=torch.tensor([True]), frame=torch.tensor([1]))
    env = SimpleNamespace(
      num_envs=num_envs,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(asset, camera),
    )
    cfg = SimpleNamespace(
      params={
        "sensor_cfg": SimpleNamespace(name="camera"),
        "asset_cfg": SimpleNamespace(name="robot"),
        "data_type": "distance_to_image_plane_noised",
        "latency_steps": (4, 7),
        "latency_resampling_time_s": 5.0,
      }
    )
    term = pose_aligned_depth_packet(cfg, env)
    term._delay_buffer.set_time_lag(torch.tensor([4], dtype=torch.int))
    outputs = []
    for step in range(11):
      asset_data.root_link_pos_w[:, 0] = 0.1 * step
      camera.refresh_mask[:] = step in (0, 5)
      if step == 5:
        camera.frame[:] = 2
        camera_data.output["distance_to_image_plane_noised"].fill_(0.8)
        camera_data.pos_w[:] = torch.tensor([[0.75, 0.0, 0.05]])
      if step == 10:
        term._delay_buffer.set_time_lag(torch.tensor([7], dtype=torch.int))
      outputs.append(term(env).clone())

    self.assertEqual(outputs[0][0, 4].item(), 1.0)
    self.assertEqual(outputs[5][0, 4].item(), 0.0)
    self.assertEqual(outputs[9][0, 4].item(), 1.0)
    torch.testing.assert_close(outputs[9][0, :4], torch.full((4,), 0.8))
    torch.testing.assert_close(outputs[9][0, 5:8], torch.tensor([0.4, 0.0, 0.0]), atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(outputs[9][0, 11:18], torch.tensor([0.25, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]))
    self.assertEqual(outputs[10][0, 4].item(), 0.0)

  def test_depth_packet_waits_for_valid_capture_and_sanitizes_depth(self) -> None:
    class FakeScene(dict):
      def __init__(self, robot, camera):
        super().__init__(robot=robot, camera=camera)
        self.sensors = {"camera": camera}

    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    asset_data = SimpleNamespace(
      root_link_pos_w=torch.tensor([[10.0, 0.0, 0.0]]),
      root_link_quat_w=identity.clone(),
      projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
    )
    camera_data = SimpleNamespace(
      output={
        "distance_to_image_plane_noised": torch.tensor(
          [[[[float("nan")], [float("inf")]], [[-float("inf")], [0.4]]]]
        )
      },
      pos_w=torch.tensor([[40.0, 0.0, 0.0]]),
      quat_w_world=identity.clone(),
    )
    camera = SimpleNamespace(
      data=camera_data,
      refresh_mask=torch.tensor([False]),
      frame=torch.tensor([1]),
    )
    env = SimpleNamespace(
      num_envs=1,
      device="cpu",
      step_dt=0.02,
      scene=FakeScene(SimpleNamespace(data=asset_data), camera),
    )
    cfg = SimpleNamespace(
      params={
        "sensor_cfg": SimpleNamespace(name="camera"),
        "asset_cfg": SimpleNamespace(name="robot"),
        "data_type": "distance_to_image_plane_noised",
        "latency_steps": (0, 0),
      }
    )
    term = pose_aligned_depth_packet(cfg, env)

    invalid = term(env)
    self.assertEqual(invalid[0, 4].item(), 0.0)
    torch.testing.assert_close(invalid[0, :4], torch.ones(4))
    torch.testing.assert_close(invalid[0, 5:8], torch.zeros(3))

    camera.refresh_mask[:] = True
    camera_data.pos_w[:] = torch.tensor([[10.25, 0.0, 0.05]])
    valid = term(env)

    self.assertEqual(valid[0, 4].item(), 1.0)
    torch.testing.assert_close(valid[0, :4], torch.tensor([1.0, 1.0, 0.0, 0.4]))
    torch.testing.assert_close(valid[0, 11:18], torch.tensor([0.25, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]))

  def test_conflicting_observation_reduces_belief(self) -> None:
    model = _model()
    prior = torch.zeros(1, 4, 6, 8)
    belief = torch.ones(1, 1, 6, 8)
    observed = torch.ones(1, 1, 6, 8)
    proprio = torch.zeros(1, 15)

    _, consistent_belief = model._spatial_update(prior, belief, prior, observed, proprio)
    _, conflicting_belief = model._spatial_update(prior, belief, torch.ones_like(prior), observed, proprio)

    self.assertGreater(consistent_belief.mean().item(), 0.99)
    self.assertLess(conflicting_belief.mean().item(), 0.05)

  def test_recurrent_collection_sequence_and_reset(self) -> None:
    model = _model()
    observations = _observations(2)

    actions = model.act(observations)
    values = model.evaluate(torch.zeros(2, 32))
    self.assertEqual(actions.shape, (2, 12))
    self.assertEqual(values.shape, (2, 1))
    self.assertEqual(model.get_hidden_states().actor.shape, (1, 2, 240))

    model.reset(torch.tensor([True, False]))
    hidden = model.get_hidden_states().actor
    self.assertEqual(torch.count_nonzero(hidden[:, 0]).item(), 0)
    self.assertGreater(torch.count_nonzero(hidden[:, 1]).item(), 0)

    sequence = observations.unsqueeze(0).expand(3, -1, -1).clone()
    masks = torch.ones(3, 2, dtype=torch.bool)
    initial_state = torch.zeros(1, 2, 240)
    sequence_actions = model.act(sequence, masks=masks, hidden_states=initial_state)
    sequence_values = model.evaluate(
      torch.zeros(3, 2, 32),
      masks=masks,
      hidden_states=torch.zeros(1, 2, 1),
    )
    self.assertEqual(sequence_actions.shape, (3, 2, 12))
    self.assertEqual(sequence_values.shape, (3, 2, 1))

  def test_recurrent_ppo_update_backpropagates_through_spatial_memory(self) -> None:
    torch.manual_seed(7)
    model = _model()
    algorithm = PPO(
      model,
      num_learning_epochs=1,
      num_mini_batches=2,
      desired_kl=None,
      device="cpu",
    )
    algorithm.init_storage(
      num_envs=4,
      num_transitions_per_env=4,
      obs_format=_obs_format(),
      num_actions=12,
    )
    initial_encoder = model.depth_encoder[0].weight.detach().clone()
    initial_predictor = model.observation_predictor.weight.detach().clone()
    initial_gate = model.update_gate.weight.detach().clone()

    for step in range(4):
      observations = _observations(4)
      observations[:, 3 + 12 + 3 : 3 + 12 + 3 + 48 * 64] += 0.03 * step
      critic_observations = torch.randn(4, 32)
      algorithm.act(observations, critic_observations)
      dones = torch.tensor([step == 1, False, step == 2, False])
      algorithm.process_env_step(
        rewards=torch.randn(4, 1),
        dones=dones,
        infos={"observations": {}, "step": {}},
        next_obs=observations,
        next_critic_obs=critic_observations,
      )
    algorithm.compute_returns(torch.randn(4, 32))
    losses, _ = algorithm.update(current_learning_iteration=0)

    self.assertTrue(torch.isfinite(losses["total_loss"]))
    self.assertFalse(torch.equal(initial_encoder, model.depth_encoder[0].weight))
    self.assertFalse(torch.equal(initial_predictor, model.observation_predictor.weight))
    self.assertFalse(torch.equal(initial_gate, model.update_gate.weight))
