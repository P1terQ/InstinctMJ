"""Instinct-RL config for G1 terrain-scan parkour."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import InstinctRlActorCriticCfg

from .instinct_rl_amp_cfg import AmpAlgoCfg, G1ParkourPPORunnerCfg


@dataclass(kw_only=True)
class G1TerrainScanPolicyCfg(InstinctRlActorCriticCfg):
  init_noise_std: float = 1.0
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  activation: str = "elu"


@dataclass(kw_only=True)
class G1TerrainScanRunnerCfg(G1ParkourPPORunnerCfg):
  experiment_name: str = "g1_terrain_scan_parkour"
  policy: object = field(default_factory=G1TerrainScanPolicyCfg)
  algorithm: object = field(default_factory=AmpAlgoCfg)
