from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl.hybrid_student import HybridTeacherPPO


class HybridActionScaleTest(unittest.TestCase):
  def test_teacher_history_and_targets_preserve_physical_joint_positions(self) -> None:
    student_scale = torch.tensor([0.35, 0.29])
    teacher_scale = torch.tensor([0.55, 0.075])
    student_offset = torch.tensor([-0.2, 0.1])
    teacher_offset = torch.tensor([-0.3, 0.2])
    ratio = teacher_scale / student_scale
    bias = (teacher_offset - student_offset) / student_scale
    raw = torch.tensor([[0.7, 0.2, -0.4, 0.6, 0.3]])
    original = raw.clone()
    teacher_action = torch.tensor([[0.8, -0.5]])
    seen = {}

    class Normalizer:
      def __call__(self, x):
        return (x - 0.4) / 2.

      def inverse(self, x):
        return x * 2. + 0.4

    norm = Normalizer()

    def blind(x):
      seen["blind"] = x.clone()
      return torch.tensor([[0.1, 0.2]])

    def depth(x):
      seen["depth"] = norm.inverse(x)
      return teacher_action

    alg = SimpleNamespace(
      student_policy_normalizer=norm,
      _blind_observation=lambda x: x,
      blind_normalizer=None,
      depth_normalizer=norm,
      blind_teacher=SimpleNamespace(act_inference=blind),
      depth_teacher=SimpleNamespace(act_inference=depth),
      actor_critic=SimpleNamespace(num_actions=2),
      convert_depth_action_scale=True,
      depth_to_student_scale=ratio,
      depth_to_student_bias=bias,
      depth_action_history_slice=slice(1, 5),
    )
    blind_label, depth_label, _, _ = HybridTeacherPPO._teacher_actions(alg, norm(raw))
    torch.testing.assert_close(raw, original)
    torch.testing.assert_close(seen["blind"], raw)
    torch.testing.assert_close(blind_label, torch.tensor([[0.1, 0.2]]))
    torch.testing.assert_close(seen["depth"][:, :1], raw[:, :1])
    student_history = raw[:, 1:].reshape(1, 2, 2)
    teacher_history = seen["depth"][:, 1:].reshape(1, 2, 2)
    torch.testing.assert_close(
      student_history * student_scale + student_offset,
      teacher_history * teacher_scale + teacher_offset,
    )
    torch.testing.assert_close(
      depth_label * student_scale + student_offset,
      teacher_action * teacher_scale + teacher_offset,
    )


if __name__ == "__main__":
  unittest.main()
