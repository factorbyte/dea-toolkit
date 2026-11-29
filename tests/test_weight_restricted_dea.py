#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""权重约束 CCR 的保证域与边界测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from radial_models import RadialModel
from weight_restricted_dea import WeightRestrictedModel


def make_data() -> DEAData:
    """2 投入 1 产出：A(1,4)、B(4,1)、C(2,2)，产出均为 1。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 4.0, 2.0], [4.0, 1.0, 2.0]]),
        desirable_output_matrix=np.array([[1.0, 1.0, 1.0]]),
    )


class WeightRestrictedTest(unittest.TestCase):
    def test_unrestricted_matches_ccr(self):
        result = WeightRestrictedModel(
            [None, None], [None]
        ).solve(make_data())
        ccr = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(make_data())
        np.testing.assert_allclose(
            result.scores, ccr.standard_scores, atol=1e-6
        )

    def test_assurance_region_reduces_scores(self):
        unrestricted = WeightRestrictedModel(
            [None, None], [None]
        ).solve(make_data())
        restricted = WeightRestrictedModel(
            [None, (1.0, 1.0)], [None]
        ).solve(make_data())
        self.assertTrue(np.all(restricted.scores <= unrestricted.scores + 1e-9))
        self.assertGreater(
            float(np.max(unrestricted.scores - restricted.scores)), 1e-6
        )
        self.assertTrue(np.all(restricted.scores <= 1.0 + 1e-9))

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            WeightRestrictedModel([None, (2.0, 1.0)], [None])
        with self.assertRaises(ValueError):
            WeightRestrictedModel([None, (-1.0, 2.0)], [None])

    def test_bound_length_mismatch(self):
        with self.assertRaises(ValueError):
            WeightRestrictedModel([None], [None]).solve(make_data())
        with self.assertRaises(ValueError):
            WeightRestrictedModel([None, None], [None, None]).solve(make_data())

    def test_records(self):
        result = WeightRestrictedModel([None, None], [None]).solve(make_data())
        record = result.to_records()[0]
        self.assertIn("score", record)
        self.assertIn("rank", record)


if __name__ == "__main__":
    unittest.main()
