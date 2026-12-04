"""AMP-PPO compatible with the original AMP_mjlab teacher."""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from instinct_rl.algorithms.ppo import PPO
from mjlab.utils.lab_api import math as math_utils


class _RunningMeanStd:
    def __init__(self, size: int, epsilon: float = 1.0e-4):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = epsilon

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().cpu().numpy()
        batch_mean = values.mean(axis=0)
        batch_var = values.var(axis=0)
        batch_count = values.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count
        m2 += np.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=values.device, dtype=values.dtype)
        var = torch.as_tensor(self.var, device=values.device, dtype=values.dtype)
        return torch.clamp((values - mean) / torch.sqrt(var + 1.0e-4), -10.0, 10.0)

    def state_dict(self) -> dict:
        return {
            "mean": torch.from_numpy(self.mean),
            "var": torch.from_numpy(self.var),
            "count": torch.tensor(self.count, dtype=torch.float64),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.mean = state_dict["mean"].cpu().numpy().copy()
        self.var = state_dict["var"].cpu().numpy().copy()
        self.count = float(state_dict["count"].item())


class _ReplayBuffer:
    def __init__(self, state_dim: int, capacity: int, device: str):
        self.states = torch.zeros(capacity, state_dim, device=device)
        self.next_states = torch.zeros_like(self.states)
        self.capacity = capacity
        self.step = 0
        self.num_samples = 0

    def insert(self, states: torch.Tensor, next_states: torch.Tensor) -> None:
        count = states.shape[0]
        first = min(count, self.capacity - self.step)
        self.states[self.step : self.step + first].copy_(states[:first])
        self.next_states[self.step : self.step + first].copy_(next_states[:first])
        remaining = count - first
        if remaining:
            self.states[:remaining].copy_(states[first:])
            self.next_states[:remaining].copy_(next_states[first:])
        self.step = (self.step + count) % self.capacity
        self.num_samples = min(self.capacity, self.num_samples + count)

    def batches(self, count: int, batch_size: int):
        for _ in range(count):
            indices = torch.randint(self.num_samples, (batch_size,), device=self.states.device)
            yield self.states[indices], self.next_states[indices]


class _ExpertTransitions:
    def __init__(self, root: str, body_names: tuple[str, ...], anchor_name: str, device: str):
        files = []
        for directory, _subdirs, names in os.walk(os.path.expanduser(root)):
            files.extend(os.path.join(directory, name) for name in sorted(names) if name.endswith(".npz"))
        if not files:
            raise ValueError(f"No converted AMP motions found under {root}")

        self.states: list[torch.Tensor] = []
        for path in sorted(files):
            raw = np.load(path)
            required = {"body_names", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"}
            missing = required - set(raw.files)
            if missing:
                raise ValueError(
                    f"{path} lacks {sorted(missing)}; regenerate it with scripts/convert_amp_g1_motions.py"
                )
            available = raw["body_names"].tolist()
            body_ids = [available.index(name) for name in body_names]
            anchor_id = available.index(anchor_name)
            pos_w = torch.as_tensor(raw["body_pos_w"][:, body_ids], device=device)
            quat_w = torch.as_tensor(raw["body_quat_w"][:, body_ids], device=device)
            anchor_pos = torch.as_tensor(raw["body_pos_w"][:, anchor_id], device=device)
            anchor_quat = torch.as_tensor(raw["body_quat_w"][:, anchor_id], device=device)
            num_frames, num_bodies = pos_w.shape[:2]
            pos_b, quat_b = math_utils.subtract_frame_transforms(
                anchor_pos[:, None].expand(-1, num_bodies, -1),
                anchor_quat[:, None].expand(-1, num_bodies, -1),
                pos_w,
                quat_w,
            )
            ori_b = math_utils.matrix_from_quat(quat_b)[..., :2]
            lin_w = torch.as_tensor(raw["body_lin_vel_w"][:, body_ids], device=device)
            ang_w = torch.as_tensor(raw["body_ang_vel_w"][:, body_ids], device=device)
            lin_b = math_utils.quat_apply_inverse(quat_w.reshape(-1, 4), lin_w.reshape(-1, 3))
            ang_b = math_utils.quat_apply_inverse(quat_w.reshape(-1, 4), ang_w.reshape(-1, 3))
            self.states.append(
                torch.cat(
                    (
                        pos_b.reshape(num_frames, -1),
                        ori_b.reshape(num_frames, -1),
                        lin_b.reshape(num_frames, -1),
                        ang_b.reshape(num_frames, -1),
                    ),
                    dim=-1,
                ).float()
            )
        self.state_dim = self.states[0].shape[1]
        if any(state.shape[1] != self.state_dim for state in self.states):
            raise ValueError("Converted AMP clips have inconsistent state dimensions")

    def batches(self, count: int, batch_size: int):
        for batch_index in range(count):
            states = self.states[batch_index % len(self.states)]
            indices = torch.randint(states.shape[0], (batch_size,), device=states.device)
            yield states[indices], states[torch.clamp(indices + 1, max=states.shape[0] - 1)]


class _AmpDiscriminator(nn.Module):
    def __init__(self, state_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = 2 * state_dim
        for output_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
            input_dim = output_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, 1)

    def forward(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat((state, next_state), dim=-1)))

    def gradient_penalty(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        expert = torch.cat((state, next_state), dim=-1).detach().requires_grad_(True)
        prediction = self.head(self.trunk(expert))
        gradient = torch.autograd.grad(
            prediction, expert, torch.ones_like(prediction), create_graph=True, retain_graph=True
        )[0]
        return 10.0 * gradient.norm(2, dim=1).square().mean()


class AMPPPO(PPO):
    """Original transition AMP semantics on top of Instinct-RL's PPO storage."""

    def __init__(
        self,
        actor_critic,
        amp_motion_files: str,
        amp_body_names: tuple[str, ...],
        amp_anchor_name: str,
        amp_reward_coef: float = 0.1,
        amp_task_reward_lerp: float = 0.75,
        amp_discr_hidden_dims: tuple[int, ...] = (1024, 512, 256),
        amp_replay_buffer_size: int = 100_000,
        amp_num_preload_transitions: int = 200_000,
        **kwargs,
    ):
        del amp_num_preload_transitions  # Logged for parity; the original runner also samples online.
        super().__init__(actor_critic, **kwargs)
        self.expert = _ExpertTransitions(amp_motion_files, tuple(amp_body_names), amp_anchor_name, self.device)
        self.discriminator = _AmpDiscriminator(self.expert.state_dim, tuple(amp_discr_hidden_dims)).to(self.device)
        self.amp_normalizer = _RunningMeanStd(self.expert.state_dim)
        self.amp_reward_coef = amp_reward_coef
        self.amp_task_reward_lerp = amp_task_reward_lerp
        self.amp_replay_buffer_size = amp_replay_buffer_size
        self.amp_storage: _ReplayBuffer | None = None
        self.optimizer = torch.optim.Adam(
            (
                {"params": self.actor_critic.parameters(), "name": "policy"},
                {"params": self.discriminator.trunk.parameters(), "weight_decay": 1.0e-3, "name": "amp_trunk"},
                {"params": self.discriminator.head.parameters(), "weight_decay": 1.0e-2, "name": "amp_head"},
            ),
            lr=self.learning_rate,
        )

    def init_storage(self, *args, **kwargs) -> None:
        super().init_storage(*args, **kwargs)
        self.amp_storage = _ReplayBuffer(self.expert.state_dim, self.amp_replay_buffer_size, self.device)

    @torch.no_grad()
    def blend_amp_reward(
        self, state: torch.Tensor, next_state: torch.Tensor, task_reward: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_n = self.amp_normalizer.normalize(state)
        next_state_n = self.amp_normalizer.normalize(next_state)
        prediction = self.discriminator(state_n, next_state_n)
        amp_reward = self.amp_reward_coef * torch.clamp(1.0 - 0.25 * (prediction - 1.0).square(), min=0.0)
        reward = (1.0 - self.amp_task_reward_lerp) * amp_reward + self.amp_task_reward_lerp * task_reward
        return reward, amp_reward

    def process_amp_env_step(
        self,
        task_rewards: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor | None,
        amp_state: torch.Tensor,
        next_amp_state: torch.Tensor,
    ) -> torch.Tensor:
        assert self.amp_storage is not None
        rewards, amp_rewards = self.blend_amp_reward(amp_state, next_amp_state, task_rewards)
        infos["step"]["amp_reward"] = amp_rewards
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if "time_outs" in infos:
            self.transition.rewards += (
                self.gamma * self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device)
            )
        self.amp_storage.insert(amp_state, next_amp_state)
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
        return rewards

    def update(self, current_learning_iteration):
        self.current_learning_iteration = current_learning_iteration
        assert self.amp_storage is not None and self.amp_storage.num_samples > 0
        losses_mean = defaultdict(float)
        stats_mean = defaultdict(float)
        updates = self.num_learning_epochs * self.num_mini_batches
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        policy_amp = self.amp_storage.batches(updates, batch_size)
        expert_amp = self.expert.batches(updates, batch_size)
        ppo_batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        effective_updates = 0
        skipped_non_finite_batches = 0.0
        for minibatch, (policy_s, policy_ns), (expert_s, expert_ns) in zip(
            ppo_batches, policy_amp, expert_amp, strict=True
        ):
            losses, _intermediate, stats = self.compute_losses(minibatch)
            policy_s_n = self.amp_normalizer.normalize(policy_s)
            policy_ns_n = self.amp_normalizer.normalize(policy_ns)
            expert_s_n = self.amp_normalizer.normalize(expert_s)
            expert_ns_n = self.amp_normalizer.normalize(expert_ns)
            policy_d = self.discriminator(policy_s_n, policy_ns_n)
            expert_d = self.discriminator(expert_s_n, expert_ns_n)
            amp_loss = 0.5 * (
                nn.functional.mse_loss(policy_d, -torch.ones_like(policy_d))
                + nn.functional.mse_loss(expert_d, torch.ones_like(expert_d))
            )
            grad_pen = self.discriminator.gradient_penalty(expert_s_n, expert_ns_n)
            total_loss = sum(
                getattr(self, name + "_coef", 1.0) * value for name, value in losses.items()
            ) + amp_loss + grad_pen
            if not torch.isfinite(total_loss):
                skipped_non_finite_batches += 1.0
                continue
            self.optimizer.zero_grad()
            total_loss.backward()
            parameters = tuple(self.actor_critic.parameters()) + tuple(self.discriminator.parameters())
            if dist.is_initialized():
                world_size = dist.get_world_size()
                for parameter in parameters:
                    if parameter.grad is not None:
                        dist.all_reduce(parameter.grad.data, op=dist.ReduceOp.SUM)
                        parameter.grad.data /= world_size
            gradients_finite = all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in parameters
            )
            if not gradients_finite:
                self.optimizer.zero_grad()
                skipped_non_finite_batches += 1.0
                continue
            grad_norm = nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            if not torch.isfinite(grad_norm):
                self.optimizer.zero_grad()
                skipped_non_finite_batches += 1.0
                continue
            stats_mean["grad_norm"] += grad_norm.detach()
            self.optimizer.step()
            self.actor_critic.clip_std(min=self.clip_min_std)
            self.amp_normalizer.update(policy_s)
            self.amp_normalizer.update(expert_s)
            for name, value in losses.items():
                losses_mean[name] += value.detach()
            losses_mean["amp_loss"] += amp_loss.detach()
            losses_mean["amp_grad_pen_loss"] += grad_pen.detach()
            for name, value in stats.items():
                stats_mean[name] += value.detach()
            stats_mean["amp_policy_pred"] += policy_d.mean().detach()
            stats_mean["amp_expert_pred"] += expert_d.mean().detach()
            effective_updates += 1

        divisor = max(effective_updates, 1)
        for values in (losses_mean, stats_mean):
            for name in values:
                values[name] = values[name] / divisor
        losses_mean["skipped_non_finite_batches"] = torch.tensor(
            skipped_non_finite_batches, device=self.device
        )
        self.storage.clear()
        self.actor_critic.clip_std(min=self.clip_min_std)
        return losses_mean, stats_mean

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["discriminator_state_dict"] = self.discriminator.state_dict()
        state["amp_normalizer_state_dict"] = self.amp_normalizer.state_dict()
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        if "discriminator_state_dict" in state_dict:
            self.discriminator.load_state_dict(state_dict["discriminator_state_dict"])
        if "amp_normalizer_state_dict" in state_dict:
            self.amp_normalizer.load_state_dict(state_dict["amp_normalizer_state_dict"])

    def distributed_data_parallel(self) -> None:
        super().distributed_data_parallel()
        if dist.is_initialized():
            for parameter in self.discriminator.parameters():
                dist.broadcast(parameter.data, src=0)
