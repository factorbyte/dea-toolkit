#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context-dependent DEA 的分层与吸引力/进步手算测试。"""

import unittest

import numpy as np

from context_dependent_dea import ContextDependentModel
from dea_core import DEAData


def make_data() -> DEAData:
    """1 投入 1 产出：A(1,1)、B(2,4)、C(4,3)，层级应为 B、A、C。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


class ContextDependentTest(unittest.TestCase):
    def test_layers(self):
        result = ContextDependentModel(comparison_distance=1, returns_to_scale="crs").solve(
            make_data()
        )
        np.testing.assert_array_equal(result.layers, [2, 1, 3])
        self.assertEqual(result.layer_members, [["B"], ["A"], ["C"]])

    def test_attractiveness_and_progress_adjacent(self):
        result = ContextDependentModel(comparison_distance=1, returns_to_scale="crs").solve(
            make_data()
        )
        # A：相对更差层 C 的吸引力 = 1/0.75 = 4/3；相对更好层 B 的进步 = 2
        # B：相对更差层 A 的吸引力 = 2；无更好层
        # C：无更差层；相对更好层 A 的进步 = 4/3
        self.assertAlmostEqual(result.attractiveness[0], 4.0 / 3.0, places=6)
        self.assertAlmostEqual(result.attractiveness[1], 2.0, places=6)
        self.assertTrue(np.isnan(result.attractiveness[2]))
        self.assertAlmostEqual(result.progress[0], 2.0, places=6)
        self.assertTrue(np.isnan(result.progress[1]))
        self.assertAlmostEqual(result.progress[2], 4.0 / 3.0, places=6)

    def test_comparison_distance_two(self):
        result = ContextDependentModel(comparison_distance=2, returns_to_scale="crs").solve(
            make_data()
        )
        # B 跨两层相对 C 的吸引力 = 8/3；C 跨两层相对 B 的进步 = 8/3
        self.assertAlmostEqual(result.attractiveness[1], 8.0 / 3.0, places=6)
        self.assertAlmostEqual(result.progress[2], 8.0 / 3.0, places=6)
        self.assertTrue(np.isnan(result.attractiveness[0]))
        self.assertTrue(np.isnan(result.progress[0]))

    def test_records_use_blank_for_missing_layer(self):
        result = ContextDependentModel(comparison_distance=1).solve(make_data())
        records = {record["dmu"]: record for record in result.to_records()}
        self.assertEqual(records["B"]["layer"], 1)
        self.assertIsNone(records["B"]["progress"])
        self.assertEqual(records["C"]["layer"], 3)
        self.assertIsNone(records["C"]["attractiveness"])


class ValidationTest(unittest.TestCase):
    def test_distance_must_be_positive(self):
        with self.assertRaises(ValueError):
            ContextDependentModel(comparison_distance=0)

    def test_requires_at_least_two_dmus(self):
        data = DEAData(["A"], np.array([[1.0]]), np.array([[1.0]]))
        with self.assertRaises(ValueError):
            ContextDependentModel().solve(data)


if __name__ == "__main__":
    unittest.main()
