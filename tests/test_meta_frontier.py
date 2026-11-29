#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共同前沿的组前沿/共同前沿/TGR 手算测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from meta_frontier import MetaFrontierModel


def make_data() -> DEAData:
    """A 组：A1(1,1)、A2(3,3)；B 组：B1(2,4)、B2(4,3)。"""
    return DEAData(
        dmu_names=["A1", "A2", "B1", "B2"],
        input_matrix=np.array([[1.0, 3.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 3.0, 4.0, 3.0]]),
        groups=["A", "A", "B", "B"],
    )


class MetaFrontierTest(unittest.TestCase):
    def test_group_meta_and_tgr(self):
        result = MetaFrontierModel("crs").solve(make_data())
        np.testing.assert_allclose(
            result.group_efficiencies, [1.0, 1.0, 1.0, 0.375], atol=1e-6
        )
        np.testing.assert_allclose(
            result.meta_efficiencies, [0.5, 0.5, 1.0, 0.375], atol=1e-6
        )
        np.testing.assert_allclose(
            result.technology_gap_ratios, [0.5, 0.5, 1.0, 1.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [False, False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 2, 1, 4])

    def test_requires_groups(self):
        data = DEAData(
            ["A", "B"], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])
        )
        with self.assertRaises(ValueError):
            MetaFrontierModel().solve(data)

    def test_requires_group_for_every_dmu(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
            groups=["A", ""],
        )
        with self.assertRaises(ValueError):
            MetaFrontierModel().solve(data)

    def test_records(self):
        result = MetaFrontierModel("crs").solve(make_data())
        record = result.to_records()[0]
        self.assertEqual(record["group"], "A")
        self.assertEqual(record["group_efficiency"], 1.0)
        self.assertEqual(record["meta_efficiency"], 0.5)
        self.assertEqual(record["technology_gap_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main()
