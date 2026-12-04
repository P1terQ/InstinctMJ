from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from instinct_mj.monitors import MonitorTerm

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from instinct_mj.monitors import MonitorTermCfg

    from .commands import PoseVelocityCommand


class ParkourRouteMonitorTerm(MonitorTerm):
    """Accumulate route outcomes separately for every configured terrain type."""

    def __init__(self, cfg: MonitorTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command: PoseVelocityCommand = env.command_manager.get_term(cfg.params["command_name"])
        self._fall_termination_names = tuple(
            cfg.params.get("fall_termination_names", ("fell_over",))
        )
        self._illegal_contact_termination_names = tuple(
            cfg.params.get("illegal_contact_termination_names", ("illegal_contact",))
        )
        self._exclude_recovery = cfg.params.get("exclude_recovery", False)
        terrain_cfg = env.scene.terrain.cfg.terrain_generator
        self._terrain_names = tuple(terrain_cfg.sub_terrains)
        proportions = np.array(
            [sub_cfg.proportion for sub_cfg in terrain_cfg.sub_terrains.values()],
            dtype=np.float64,
        )
        proportions /= proportions.sum()
        cumulative = np.cumsum(proportions)
        self._column_names = tuple(
            self._terrain_names[
                int(np.min(np.where(column / terrain_cfg.num_cols + 0.001 < cumulative)[0]))
            ]
            for column in range(terrain_cfg.num_cols)
        )
        self._totals = {
            name: {
                "episodes": 0.0,
                "success": 0.0,
                "progress": 0.0,
                "max_progress": 0.0,
                "stall_steps": 0.0,
                "active_steps": 0.0,
                "success_time": 0.0,
                "fall": 0.0,
                "illegal_contact": 0.0,
            }
            for name in self._terrain_names
        }

    def reset_idx(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self._env.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        valid = self._env.episode_length_buf[env_ids] > 0
        valid &= ~self._command.is_standing_env[env_ids]
        valid &= ~self._command.random_velocity_indices[env_ids]
        if self._exclude_recovery:
            recovery_mask = getattr(self._env.termination_manager, "_recovery_env_mask", None)
            if recovery_mask is not None:
                valid &= ~recovery_mask[env_ids]
        env_ids = env_ids[valid]
        if env_ids.numel() == 0:
            return

        terrain_columns = self._env.scene.terrain.terrain_types[env_ids]
        fell = self._termination_values(self._fall_termination_names, env_ids)
        illegal = self._termination_values(self._illegal_contact_termination_names, env_ids)
        for column, terrain_name in enumerate(self._column_names):
            selected = terrain_columns == column
            if not torch.any(selected):
                continue
            selected_ids = env_ids[selected]
            success = self._command.goal_success[selected_ids]
            total = self._totals[terrain_name]
            total["episodes"] += float(selected_ids.numel())
            total["success"] += success.float().sum().item()
            total["progress"] += (
                self._command.initial_goal_distance[selected_ids]
                - self._command.goal_distance[selected_ids]
            ).sum().item()
            total["max_progress"] += self._command.max_forward_progress[selected_ids].sum().item()
            total["stall_steps"] += self._command.stall_steps[selected_ids].sum().item()
            total["active_steps"] += self._command.command_active_steps[selected_ids].sum().item()
            total["success_time"] += self._command.success_time[selected_ids][success].sum().item()
            total["fall"] += fell[selected].float().sum().item()
            total["illegal_contact"] += illegal[selected].float().sum().item()

    def _termination_values(self, names: tuple[str, ...], env_ids: torch.Tensor) -> torch.Tensor:
        values = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        for name in names:
            if name in self._env.termination_manager.active_terms:
                values |= self._env.termination_manager.get_term(name)[env_ids]
        return values

    def get_log(self, is_episode=False) -> dict[str, float]:
        if not is_episode:
            return {}
        logs: dict[str, float] = {}
        for terrain_name, total in self._totals.items():
            episodes = max(total["episodes"], 1.0)
            successes = max(total["success"], 1.0)
            active_steps = max(total["active_steps"], 1.0)
            prefix = f"{terrain_name}_"
            logs[prefix + "success_rate"] = total["success"] / episodes
            logs[prefix + "forward_progress"] = total["progress"] / episodes
            logs[prefix + "max_forward_progress"] = total["max_progress"] / episodes
            logs[prefix + "stall_ratio"] = total["stall_steps"] / active_steps
            logs[prefix + "time_to_success"] = total["success_time"] / successes
            logs[prefix + "fall_rate"] = total["fall"] / episodes
            logs[prefix + "illegal_contact_rate"] = total["illegal_contact"] / episodes
            logs[prefix + "episode_count"] = total["episodes"]
        return logs
