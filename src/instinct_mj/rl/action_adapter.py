"""Action-space conversion helpers for teacher-to-student distillation."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch


@dataclass(frozen=True)
class JointPositionActionAdapter:
    """Convert normalized actions through physical joint-position targets."""

    source_joint_names: Sequence[str]
    source_default_pos: torch.Tensor
    source_scale: torch.Tensor
    target_joint_names: Sequence[str]
    target_default_pos: torch.Tensor
    target_scale: torch.Tensor

    def __post_init__(self) -> None:
        source_names = tuple(self.source_joint_names)
        target_names = tuple(self.target_joint_names)
        if len(source_names) != len(set(source_names)) or len(target_names) != len(set(target_names)):
            raise ValueError("Joint names must be unique")
        if set(source_names) != set(target_names):
            raise ValueError("Source and target action spaces must contain the same joints")
        for name, value, expected in (
            ("source_default_pos", self.source_default_pos, len(source_names)),
            ("source_scale", self.source_scale, len(source_names)),
            ("target_default_pos", self.target_default_pos, len(target_names)),
            ("target_scale", self.target_scale, len(target_names)),
        ):
            if value.shape[-1] != expected:
                raise ValueError(f"{name} has {value.shape[-1]} values, expected {expected}")
        if torch.any(self.source_scale == 0) or torch.any(self.target_scale == 0):
            raise ValueError("Action scales must be non-zero")

    def source_to_joint_target(self, source_action: torch.Tensor) -> torch.Tensor:
        """Decode a source teacher action into physical joint-position targets."""
        return self.source_default_pos.to(source_action) + source_action * self.source_scale.to(source_action)

    def joint_target_to_target_action(self, joint_target: torch.Tensor) -> torch.Tensor:
        """Encode source-ordered physical targets in the target action space."""
        source_index = {name: index for index, name in enumerate(self.source_joint_names)}
        reorder = torch.tensor(
            [source_index[name] for name in self.target_joint_names],
            device=joint_target.device,
            dtype=torch.long,
        )
        target_ordered = joint_target.index_select(-1, reorder)
        return (target_ordered - self.target_default_pos.to(joint_target)) / self.target_scale.to(joint_target)

    def adapt(self, source_action: torch.Tensor) -> torch.Tensor:
        """Map teacher actions to the student's normalized action representation."""
        return self.joint_target_to_target_action(self.source_to_joint_target(source_action))
