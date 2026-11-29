#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""窗口分析的窗口计数与效率测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from window_analysis import WindowAnalysisModel


def make_panel() -> DEAData:
    """A 实体在前沿，B 实体投入更高；3 个期别。"""
    return DEAData(
        dmu_names=[
            "A-2021", "A-2022", "A-2023",
            "B-2021", "B-2022", "B-2023",
        ],
        input_matrix=np.array([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]]),
        desirable_output_matrix=np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
        periods=["2021", "2022", "2023", "2021", "2022", "2023"],
        entities=["A", "A", "A", "B", "B", "B"],
    )


class WindowAnalysisTest(unittest.TestCase):
    def test_window_counts_and_scores(self):
        result = WindowAnalysisModel(window_width=2, returns_to_scale="crs").solve(
            make_panel()
        )
        np.testing.assert_array_equal(
            result.window_counts, [1, 2, 1, 1, 2, 1]
        )
        self.assertTrue(np.all(result.average_scores >= 0.0))
        self.assertTrue(np.all(result.average_scores <= 1.0 + 1e-9))
        np.testing.assert_allclose(
            result.average_scores[:3], [1.0, 1.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            result.average_scores[3:], [0.5, 0.5, 0.5], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [True, True, True, False, False, False])

    def test_window_width_larger_than_periods_rejected(self):
        with self.assertRaises(ValueError):
            WindowAnalysisModel(window_width=4).solve(make_panel())

    def test_records(self):
        result = WindowAnalysisModel(window_width=2).solve(make_panel())
        record = result.to_records()[0]
        self.assertEqual(record["entity"], "A")
        self.assertEqual(record["period"], "2021")
        self.assertEqual(record["window_count"], 1)


if __name__ == "__main__":
    unittest.main()
