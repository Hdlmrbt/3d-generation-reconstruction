"""CPU smoke tests: python -m unittest discover -s tests."""

import unittest

import torch

from src.metrics import mmd_cov, pairwise_cd


class MetricsSmokeTests(unittest.TestCase):
    def setUp(self):
        # Single-point clouds make the squared Chamfer distances hand-checkable.
        self.reference = torch.tensor([[[0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])

    def test_pairwise_chamfer_preserves_distances_across_chunks(self):
        expected = torch.tensor([[0.0, 8.0], [8.0, 0.0]])
        for chunk in (1, 2):
            with self.subTest(chunk=chunk):
                actual = pairwise_cd(self.reference, self.reference, chunk=chunk)
                torch.testing.assert_close(actual, expected)

    def test_partial_coverage_averages_over_every_reference(self):
        # Only the first reference has a matching generated cloud.
        generated = self.reference[:1]
        for chunk in (1, 2):
            with self.subTest(chunk=chunk):
                mmd, coverage = mmd_cov(generated, self.reference, chunk=chunk)
                self.assertAlmostEqual(mmd, 4.0)
                self.assertAlmostEqual(coverage, 0.5)

    def test_complete_coverage_for_identical_clouds(self):
        mmd, coverage = mmd_cov(self.reference, self.reference, chunk=1)
        self.assertAlmostEqual(mmd, 0.0)
        self.assertAlmostEqual(coverage, 1.0)
