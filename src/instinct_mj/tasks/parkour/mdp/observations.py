"""Parkour-specific observation terms."""

from __future__ import annotations

import torch
from mjlab.envs.mdp import height_scan
from mjlab.managers import ManagerTermBase, ManagerTermBaseCfg


class noisy_height_scan(ManagerTermBase):
  """Height scan with LocoScan-style noise gated by curriculum alpha."""

  def __init__(self, cfg: ManagerTermBaseCfg, env):
    super().__init__(env)
    self.sensor_name = cfg.params.get("sensor_name", "terrain_scan")
    self.offset = float(cfg.params.get("offset", 0.0))
    self.miss_value = cfg.params.get("miss_value", None)
    self.initial_noise_alpha = float(cfg.params.get("initial_noise_alpha", 0.0))
    self.height_measurements_per_env_resampling_s = float(
      cfg.params.get("height_measurements_per_env_resampling_s", 1.0)
    )
    self.height_measurements_per_step_z_noise_std = float(
      cfg.params.get("height_measurements_per_step_z_noise_std", 0.02)
    )
    self.height_measurements_per_env_noise_prob = float(
      cfg.params.get("height_measurements_per_env_noise_prob", 0.3)
    )
    self.height_measurements_per_env_z_noise_std = float(
      cfg.params.get("height_measurements_per_env_z_noise_std", 0.05)
    )
    self.scan_map_tilt_prob = float(cfg.params.get("scan_map_tilt_prob", 0.3))
    self.scan_map_tilt_max_rad = float(cfg.params.get("scan_map_tilt_max_rad", 0.07))
    self.scan_dropout_prob = float(cfg.params.get("scan_dropout_prob", 0.0))
    self.scan_outlier_prob = float(cfg.params.get("scan_outlier_prob", 0.0))
    self.scan_outlier_std = float(cfg.params.get("scan_outlier_std", 0.35))
    self.scan_dist_noise_scale = float(cfg.params.get("scan_dist_noise_scale", 0.0))
    self.scan_delay_prob_start = float(cfg.params.get("scan_delay_prob_start", 0.2))
    self.scan_delay_prob_end = float(cfg.params.get("scan_delay_prob_end", 0.8))
    self.scan_delay_min_steps = int(cfg.params.get("scan_delay_min_steps", 5))
    self.scan_delay_max_steps = int(cfg.params.get("scan_delay_max_steps", 9))
    if self.scan_delay_min_steps < 1 or self.scan_delay_max_steps < self.scan_delay_min_steps:
      raise ValueError(
        "scan_delay_min_steps must be >= 1 and scan_delay_max_steps must be >= scan_delay_min_steps."
      )

    self.scan_noise_alpha = torch.full(
      (env.num_envs,),
      self.initial_noise_alpha,
      dtype=torch.float,
      device=env.device,
    )
    self._resampling_steps = max(1, round(self.height_measurements_per_env_resampling_s / env.step_dt))
    self._last_resample_step = -1
    self._per_env_z_noise = torch.zeros(env.num_envs, device=env.device)
    self._map_tilt = torch.zeros(env.num_envs, 2, device=env.device)
    self._history: torch.Tensor | None = None

  def set_noise_alpha(self, alpha: float | torch.Tensor) -> torch.Tensor:
    alpha_tensor = torch.as_tensor(alpha, dtype=torch.float, device=self.device)
    if alpha_tensor.ndim == 0:
      alpha_tensor = alpha_tensor.expand(self.num_envs)
    self.scan_noise_alpha.copy_(torch.clamp(alpha_tensor, 0.0, 1.0))
    return self.scan_noise_alpha

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._per_env_z_noise[env_ids] = 0.0
    self._map_tilt[env_ids] = 0.0
    if self._history is not None:
      self._history[env_ids] = 0.0

  def _local_scan_offsets(self, env, width: int) -> torch.Tensor | None:
    sensor = env.scene[self.sensor_name]
    local_offsets = getattr(sensor, "_local_offsets", None)
    if local_offsets is None:
      return None
    num_frames = max(1, int(getattr(sensor, "num_frames", 1)))
    offsets = local_offsets[:, :2].repeat(num_frames, 1)
    if offsets.shape[0] != width:
      return None
    return offsets

  def _sample_env_noise(self, step: int) -> None:
    if self._last_resample_step >= 0 and (step - self._last_resample_step) < self._resampling_steps:
      return
    self._last_resample_step = step
    alpha = self.scan_noise_alpha
    noise_mask = torch.rand(self.num_envs, device=self.device) < (
      self.height_measurements_per_env_noise_prob * alpha
    )
    z_std = self.height_measurements_per_env_z_noise_std * alpha * noise_mask
    self._per_env_z_noise[:] = torch.randn_like(self._per_env_z_noise) * z_std

    tilt_prob = self.scan_map_tilt_prob * alpha
    tilt_max = self.scan_map_tilt_max_rad * alpha
    self._map_tilt.zero_()
    tilt_mask = torch.rand(self.num_envs, device=self.device) < tilt_prob
    if torch.any(tilt_mask):
      sampled_tilt = 2.0 * torch.rand(self.num_envs, 2, device=self.device) - 1.0
      sampled_tilt *= tilt_max.unsqueeze(1)
      self._map_tilt[tilt_mask] = sampled_tilt[tilt_mask]

  def _apply_scan_noise(self, env, heights: torch.Tensor) -> torch.Tensor:
    step = int(getattr(env, "common_step_counter", 0))
    self._sample_env_noise(step)
    alpha = self.scan_noise_alpha
    noisy_heights = heights + self._per_env_z_noise.unsqueeze(1)
    noisy_heights += (
      torch.randn_like(noisy_heights)
      * self.height_measurements_per_step_z_noise_std
      * alpha.unsqueeze(1)
    )

    offsets = self._local_scan_offsets(env, heights.shape[1])
    if offsets is not None and torch.any(self._map_tilt != 0.0):
      noisy_heights += (
        offsets[:, 0].unsqueeze(0) * self._map_tilt[:, 1:2]
        + offsets[:, 1].unsqueeze(0) * self._map_tilt[:, 0:1]
      )
      if self.scan_dist_noise_scale > 0.0:
        dist = torch.linalg.norm(offsets, dim=1).unsqueeze(0)
        dist_std = self.height_measurements_per_step_z_noise_std * dist * self.scan_dist_noise_scale / 0.5
        noisy_heights += torch.randn_like(noisy_heights) * dist_std * alpha.unsqueeze(1)

    if self.scan_dropout_prob > 0.0:
      dropout_prob = self.scan_dropout_prob * alpha.unsqueeze(1)
      dropout_mask = torch.rand_like(noisy_heights) < dropout_prob
      noisy_heights[dropout_mask] = 0.0

    if self.scan_outlier_prob > 0.0:
      outlier_prob = self.scan_outlier_prob * alpha.unsqueeze(1)
      outlier_mask = torch.rand_like(noisy_heights) < outlier_prob
      outlier_noise = torch.randn_like(noisy_heights) * self.scan_outlier_std * alpha.unsqueeze(1)
      noisy_heights[outlier_mask] += outlier_noise[outlier_mask]

    return noisy_heights

  def _delay_scan(self, env, noisy_heights: torch.Tensor) -> torch.Tensor:
    history_len = max(self.scan_delay_max_steps, 1)
    if self._history is None or self._history.shape[-1] != noisy_heights.shape[1]:
      self._history = torch.stack([noisy_heights] * history_len, dim=1)

    reset_mask = env.episode_length_buf <= 1
    self._history = torch.cat((self._history[:, 1:].clone(), noisy_heights.unsqueeze(1)), dim=1)
    if torch.any(reset_mask):
      self._history[reset_mask] = noisy_heights[reset_mask].unsqueeze(1).repeat(1, history_len, 1)

    alpha = self.scan_noise_alpha
    delay_prob = torch.clamp(
      self.scan_delay_prob_start + alpha * (self.scan_delay_prob_end - self.scan_delay_prob_start),
      0.0,
      1.0,
    )
    use_delay = torch.rand(self.num_envs, device=self.device) < delay_prob
    delayed_steps = torch.randint(
      self.scan_delay_min_steps,
      self.scan_delay_max_steps + 1,
      (self.num_envs,),
      device=self.device,
    )
    current_steps = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
    delay_steps = torch.where(use_delay, delayed_steps, current_steps)
    delay_steps = torch.clamp(delay_steps, max=history_len)
    env_ids = torch.arange(self.num_envs, device=self.device)
    return self._history[env_ids, history_len - delay_steps]

  def __call__(
    self,
    env,
    sensor_name: str | None = None,
    offset: float | None = None,
    miss_value: float | None = None,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    sensor_name = self.sensor_name if sensor_name is None else sensor_name
    offset = self.offset if offset is None else offset
    miss_value = self.miss_value if miss_value is None else miss_value
    heights = height_scan(env, sensor_name=sensor_name, offset=offset, miss_value=miss_value)
    noisy_heights = self._apply_scan_noise(env, heights)
    return self._delay_scan(env, noisy_heights)
