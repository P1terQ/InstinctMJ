from __future__ import annotations

import unittest

import torch

from instinct_mj.utils.noise.noise_model import _add_depth_artifacts


class DepthNoiseTest(unittest.TestCase):
  def test_depth_artifacts_keep_grid_sample_dimensions_nonzero(self) -> None:
    data = torch.ones((1, 4, 4, 1))

    result = _add_depth_artifacts(
      data,
      artifacts_prob=1.0,
      artifacts_height_mean_std=(0.0, 0.0),
      artifacts_width_mean_std=(0.0, 0.0),
      device="cpu",
    )

    self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
  unittest.main()
