"""Task-local runner that preserves the original AMP transition semantics."""

from __future__ import annotations

import torch

from instinct_mj.rl.compact_runner import CompactOnPolicyRunner


class AmpOnPolicyRunner(CompactOnPolicyRunner):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._history_length = 4
    self._history_term_dims = {
      group: tuple(int(torch.tensor(shape).prod().item()) for shape in self.env.get_obs_segments(group).values())
      for group in ("policy", "critic")
    }
    for group, term_dims in self._history_term_dims.items():
      invalid = tuple(dim for dim in term_dims if dim % self._history_length != 0)
      if invalid:
        raise ValueError(
          f"{group} observation terms must all contain {self._history_length} history frames; "
          f"non-divisible flattened dimensions: {invalid}"
        )
    _obs, extras = self.env.get_observations()
    self._amp_state = extras["observations"]["amp"].to(self.device)

  def _to_time_major(self, observations: torch.Tensor, group: str) -> torch.Tensor:
    term_dims = self._history_term_dims[group]
    chunks = torch.split(observations, term_dims, dim=1)
    histories = [chunk.reshape(chunk.shape[0], self._history_length, -1) for chunk in chunks]
    return torch.cat(histories, dim=2).flatten(start_dim=1)

  def learn(self, *args, **kwargs):
    get_observations = self.env.get_observations

    def get_time_major_observations():
      obs, extras = get_observations()
      obs = self._to_time_major(obs, "policy")
      critic_obs = extras["observations"].get("critic")
      if critic_obs is not None:
        critic_obs = self._to_time_major(critic_obs, "critic")
        extras["observations"]["critic"] = critic_obs
      extras["observations"]["policy"] = obs
      for group_name, normalizer in self.normalizers.items():
        if group_name == "policy":
          obs = normalizer(obs)
          extras["observations"]["policy"] = obs
        elif group_name == "critic" and critic_obs is not None:
          extras["observations"]["critic"] = normalizer(critic_obs)
      return obs, extras

    self.env.get_observations = get_time_major_observations
    try:
      return super().learn(*args, **kwargs)
    finally:
      self.env.get_observations = get_observations

  def rollout_step(self, obs, critic_obs):
    actions = self.alg.act(obs, critic_obs)
    next_obs, task_rewards, dones, infos = self.env.step(actions)
    next_critic_obs = infos["observations"].get("critic")
    next_amp_state = infos["observations"]["amp"].to(self.device)
    next_obs = self._to_time_major(next_obs.to(self.device), "policy")
    task_rewards = task_rewards.to(self.device)
    dones = dones.to(self.device)
    next_critic_obs = (
      self._to_time_major(next_critic_obs.to(self.device), "critic")
      if next_critic_obs is not None else None
    )

    for group_name, normalizer in self.normalizers.items():
      if group_name == "policy":
        next_obs = normalizer(next_obs)
        infos["observations"]["policy"] = next_obs
      elif group_name == "critic":
        next_critic_obs = normalizer(next_critic_obs)
        infos["observations"]["critic"] = next_critic_obs

    terminal_amp_state = next_amp_state.clone()
    reset_ids = (dones > 0).nonzero(as_tuple=False).flatten()
    if reset_ids.numel() > 0:
      terminal_amp_state[reset_ids] = self._amp_state[reset_ids]
    rewards = self.alg.process_amp_env_step(
      task_rewards,
      dones,
      infos,
      next_obs,
      next_critic_obs,
      self._amp_state,
      terminal_amp_state,
    )
    self._amp_state = next_amp_state
    return next_obs, next_critic_obs, rewards, dones, infos

  def get_inference_policy(self, device=None):
    policy = super().get_inference_policy(device=device)
    return lambda observations: policy(self._to_time_major(observations, "policy"))

  def export_as_onnx(self, obs, export_model_dir):
    return super().export_as_onnx(self._to_time_major(obs, "policy"), export_model_dir)


class ContractAlignedAmpOnPolicyRunner(CompactOnPolicyRunner):
  """AMP runner that preserves the environment's observation layout."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    _obs, extras = self.env.get_observations()
    self._amp_state = extras["observations"]["amp"].to(self.device)

  def rollout_step(self, obs, critic_obs):
    actions = self.alg.act(obs, critic_obs)
    next_obs, task_rewards, dones, infos = self.env.step(actions)
    next_critic_obs = infos["observations"].get("critic")
    next_amp_state = infos["observations"]["amp"].to(self.device)
    next_obs = next_obs.to(self.device)
    task_rewards = task_rewards.to(self.device)
    dones = dones.to(self.device)
    next_critic_obs = next_critic_obs.to(self.device) if next_critic_obs is not None else None

    for group_name, normalizer in self.normalizers.items():
      if group_name == "policy":
        next_obs = normalizer(next_obs)
        infos["observations"]["policy"] = next_obs
      elif group_name == "critic" and next_critic_obs is not None:
        next_critic_obs = normalizer(next_critic_obs)
        infos["observations"]["critic"] = next_critic_obs

    terminal_amp_state = next_amp_state.clone()
    reset_ids = (dones > 0).nonzero(as_tuple=False).flatten()
    if reset_ids.numel() > 0:
      terminal_amp_state[reset_ids] = self._amp_state[reset_ids]
    rewards = self.alg.process_amp_env_step(
      task_rewards,
      dones,
      infos,
      next_obs,
      next_critic_obs,
      self._amp_state,
      terminal_amp_state,
    )
    self._amp_state = next_amp_state
    return next_obs, next_critic_obs, rewards, dones, infos
