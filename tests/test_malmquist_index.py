#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Malmquist / Malmquist-Luenberger 面板手算与平衡性测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from malmquist_index import MalmquistModel


def make_improvement_panel() -> DEAData:
    """A 从 (2,1) 改善到 (2,4)，B 保持 (2,4)；A 的 M=4。"""
    return DEAData(
        dmu_names=["A-2021", "B-2021", "A-2022", "B-2022"],
        input_matrix=np.array([[2.0, 2.0, 2.0, 2.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 4.0, 4.0]]),
        periods=["2021", "2021", "2022", "2022"],
        entities=["A", "B", "A", "B"],
    )


def make_no_change_panel() -> DEAData:
    """两期均为前沿且比例不变：A(1,1)→(2,2)，B(2,2)→(4,4)。"""
    return DEAData(
        dmu_names=["A-2021", "B-2021", "A-2022", "B-2022"],
        input_matrix=np.array([[1.0, 2.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 2.0, 2.0, 4.0]]),
        periods=["2021", "2021", "2022", "2022"],
        entities=["A", "B", "A", "B"],
    )


class MalmquistTest(unittest.TestCase):
    def test_output_oriented_malmquist(self):
        result = MalmquistModel("malmquist", "crs").solve(make_improvement_panel())
        np.testing.assert_allclose(result.malmquist, [4.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(result.efficiency_change, [4.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(result.technical_change, [1.0, 1.0], atol=1e-6)
        np.testing.assert_array_equal(result.valid_mask, [True, True])

    def test_no_change_panel(self):
        result = MalmquistModel("malmquist", "crs").solve(make_no_change_panel())
        np.testing.assert_allclose(result.malmquist, [1.0, 1.0], atol=1e-6)

    def test_ml_with_constant_bad_output(self):
        data = make_improvement_panel()
        with_bad = DEAData(
            data.dmu_names,
            data.input_matrix,
            data.desirable_output_matrix,
            undesirable_output_matrix=np.ones((1, 4)),
            periods=data.periods,
            entities=data.entities,
        )
        result = MalmquistModel("ml", "crs").solve(with_bad)
        np.testing.assert_allclose(result.malmquist, [1.0, 1.0], atol=1e-6)
        np.testing.assert_array_equal(result.valid_mask, [True, True])

    def test_global_frontier_malmquist(self):
        result = MalmquistModel(
            "malmquist", "crs", frontier_mode="global"
        ).solve(make_improvement_panel())
        np.testing.assert_allclose(result.malmquist, [4.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(result.efficiency_change, [4.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(result.technical_change, [1.0, 1.0], atol=1e-6)

    def test_global_frontier_no_change_panel(self):
        result = MalmquistModel(
            "malmquist", "crs", frontier_mode="global"
        ).solve(make_no_change_panel())
        np.testing.assert_allclose(result.malmquist, [1.0, 1.0], atol=1e-6)

    def test_global_frontier_ml(self):
        data = make_improvement_panel()
        with_bad = DEAData(
            data.dmu_names,
            data.input_matrix,
            data.desirable_output_matrix,
            undesirable_output_matrix=np.ones((1, 4)),
            periods=data.periods,
            entities=data.entities,
        )
        result = MalmquistModel(
            "ml", "crs", frontier_mode="global"
        ).solve(with_bad)
        # A 的期望产出从 1 改善到 4，非期望产出不变；全局 ML 反映这一改善。
        np.testing.assert_allclose(result.malmquist, [1.6, 1.0], atol=1e-6)

    def test_unbalanced_panel_rejected(self):
        data = DEAData(
            dmu_names=["A-2021", "B-2021", "A-2022"],
            input_matrix=np.array([[1.0, 2.0, 2.0]]),
            desirable_output_matrix=np.array([[1.0, 2.0, 2.0]]),
            periods=["2021", "2021", "2022"],
            entities=["A", "B", "A"],
        )
        with self.assertRaises(ValueError):
            MalmquistModel("malmquist").solve(data)

    def test_invalid_index_type(self):
        with self.assertRaises(ValueError):
            MalmquistModel("ml_index")

    def test_invalid_frontier_mode(self):
        with self.assertRaises(ValueError):
            MalmquistModel("ml", frontier_mode="rolling")

    def test_records(self):
        result = MalmquistModel("malmquist").solve(make_improvement_panel())
        record = result.to_records()[0]
        self.assertEqual(record["entity"], "A")
        self.assertEqual(record["malmquist"], 4.0)
        self.assertEqual(record["valid"], 1)


if __name__ == "__main__":
    unittest.main()
