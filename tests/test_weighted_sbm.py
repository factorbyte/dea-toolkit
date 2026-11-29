#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""加权 SBM 的权重归一化与默认兼容性测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from super_sbm import SBMModel, SBMWeights


class WeightedSBMTest(unittest.TestCase):
    def setUp(self):
        self.data = DEAData.demo()

    def test_equal_weights_match_default_standard_sbm(self):
        default_result = SBMModel(score_mode="standard").solve(self.data)
        explicit_result = SBMModel(
            score_mode="standard",
            weights=SBMWeights(
                input_weights=[1.0, 1.0, 1.0],
                output_weights=[1.0, 1.0],
            ),
        ).solve(self.data)
        np.testing.assert_allclose(
            explicit_result.final_scores, default_result.final_scores, atol=1e-12
        )
        self.assertFalse(default_result.weighted)
        self.assertTrue(explicit_result.weighted)

    def test_weights_are_normalized_within_each_group(self):
        first_result = SBMModel(
            score_mode="standard",
            weights=SBMWeights(
                input_weights=[2.0, 1.0, 1.0],
                output_weights=[1.0, 3.0],
            ),
        ).solve(self.data)
        second_result = SBMModel(
            score_mode="standard",
            weights=SBMWeights(
                input_weights=[20.0, 10.0, 10.0],
                output_weights=[5.0, 15.0],
            ),
        ).solve(self.data)
        np.testing.assert_allclose(
            first_result.final_scores, second_result.final_scores, atol=1e-12
        )

    def test_custom_weights_change_scores(self):
        default_result = SBMModel(score_mode="standard").solve(self.data)
        weighted_result = SBMModel(
            score_mode="standard",
            weights=SBMWeights(
                input_weights=[10.0, 1.0, 1.0],
                output_weights=[1.0, 1.0],
            ),
        ).solve(self.data)
        self.assertGreater(
            float(np.max(np.abs(weighted_result.final_scores - default_result.final_scores))),
            1e-6,
        )

    def test_invalid_weight_length(self):
        with self.assertRaises(ValueError):
            SBMModel(weights=SBMWeights(input_weights=[1.0, 1.0])).solve(self.data)
        with self.assertRaises(ValueError):
            SBMModel(weights=SBMWeights(output_weights=[1.0])).solve(self.data)

    def test_non_positive_weights_rejected(self):
        with self.assertRaises(ValueError):
            SBMModel(weights=SBMWeights(input_weights=[1.0, 0.0, 1.0])).solve(self.data)
        with self.assertRaises(ValueError):
            SBMModel(weights=SBMWeights(output_weights=[1.0, -1.0])).solve(self.data)

    def test_weighted_super_efficiency_is_at_least_one_for_efficient_units(self):
        result = SBMModel(
            score_mode="super",
            weights=SBMWeights(
                input_weights=[2.0, 1.0, 1.0],
                output_weights=[1.0, 1.0],
            ),
        ).solve(self.data)
        self.assertTrue(np.all(result.super_efficiency_scores[result.efficiency_mask] >= 1.0 - 1e-6))


if __name__ == "__main__":
    unittest.main()
