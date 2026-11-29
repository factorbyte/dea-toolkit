#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simar-Wilson Bootstrap DEA 的统计性质与可复现性测试。"""

import unittest

import numpy as np

from bootstrap_dea import BootstrapDEAModel, BootstrapSettings
from dea_core import DEAData
from radial_models import RadialModel


class BootstrapDEATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = DEAData.demo()
        cls.result = BootstrapDEAModel(
            BootstrapSettings(repetitions=10, random_seed=7)
        ).solve(cls.data)

    def test_original_scores_match_radial_model(self):
        expected = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(self.data).standard_scores
        np.testing.assert_allclose(self.result.original_scores, expected, atol=1e-9)

    def test_reproducible_with_same_seed(self):
        repeated = BootstrapDEAModel(
            BootstrapSettings(repetitions=10, random_seed=7)
        ).solve(self.data)
        np.testing.assert_allclose(
            self.result.bootstrap_means, repeated.bootstrap_means, atol=1e-12
        )
        np.testing.assert_allclose(
            self.result.confidence_lower, repeated.confidence_lower, atol=1e-12
        )
        np.testing.assert_allclose(
            self.result.confidence_upper, repeated.confidence_upper, atol=1e-12
        )

    def test_bias_and_corrected_score_relations(self):
        np.testing.assert_allclose(
            self.result.biases,
            self.result.bootstrap_means - self.result.original_scores,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.result.corrected_scores,
            2.0 * self.result.original_scores - self.result.bootstrap_means,
            atol=1e-12,
        )

    def test_confidence_intervals_are_ordered_and_bounded(self):
        self.assertTrue(np.all(self.result.confidence_lower <= self.result.confidence_upper))
        self.assertTrue(np.all(self.result.confidence_lower >= 0.0))
        self.assertTrue(np.all(self.result.confidence_upper <= 1.0 + 1e-12))
        self.assertTrue(np.all(self.result.standard_errors >= 0.0))

    def test_zero_bandwidth_uses_empirical_bootstrap(self):
        result = BootstrapDEAModel(
            BootstrapSettings(
                repetitions=5, random_seed=1, smoothing_bandwidth=0.0
            )
        ).solve(self.data)
        self.assertEqual(result.smoothing_bandwidth, 0.0)
        self.assertTrue(any("不平滑" in note for note in result.notes))

    def test_repetitions_count(self):
        self.assertEqual(self.result.repetitions, 10)
        self.assertEqual(self.result.bootstrap_means.shape, (12,))


class ValidationTest(unittest.TestCase):
    def test_invalid_repetitions(self):
        with self.assertRaises(ValueError):
            BootstrapDEAModel(BootstrapSettings(repetitions=0))

    def test_invalid_confidence_level(self):
        with self.assertRaises(ValueError):
            BootstrapDEAModel(BootstrapSettings(confidence_level=1.0))

    def test_negative_bandwidth(self):
        with self.assertRaises(ValueError):
            BootstrapDEAModel(BootstrapSettings(smoothing_bandwidth=-0.1))

    def test_requires_at_least_two_dmus(self):
        data = DEAData(["A"], np.array([[1.0]]), np.array([[1.0]]))
        settings = BootstrapSettings(repetitions=2)
        with self.assertRaises(ValueError):
            BootstrapDEAModel(settings).solve(data)


if __name__ == "__main__":
    unittest.main()
