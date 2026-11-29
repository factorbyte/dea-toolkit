#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""radial_models.py 的手算基准与不变量测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from radial_models import RadialModel


def make_ccr_data() -> DEAData:
    """1 投入 1 产出：A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


def make_bcc_data() -> DEAData:
    """VRS 图形验证：A(2,2)、B(3,6)、C(5,8)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[2.0, 3.0, 5.0]]),
        desirable_output_matrix=np.array([[2.0, 6.0, 8.0]]),
    )


class CCRInputOrientedTest(unittest.TestCase):
    def test_standard_scores(self):
        result = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(make_ccr_data())
        np.testing.assert_allclose(result.final_scores, [0.5, 1.0, 0.375], atol=1e-6)
        np.testing.assert_allclose(result.standard_radial_values, [0.5, 1.0, 0.375], atol=1e-6)
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])

    def test_super_efficiency(self):
        result = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="super"
        ).solve(make_ccr_data())
        np.testing.assert_allclose(result.final_scores, [0.5, 2.0, 0.375], atol=1e-6)
        self.assertAlmostEqual(result.super_radial_values[1], 2.0, places=6)
        self.assertTrue(result.super_feasible[1])
        self.assertTrue(np.isnan(result.super_efficiency_scores[0]))
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])


class CCROutputOrientedTest(unittest.TestCase):
    def test_standard_scores_mirror_input_orientation(self):
        result = RadialModel(
            orientation="output", returns_to_scale="crs", score_mode="standard"
        ).solve(make_ccr_data())
        np.testing.assert_allclose(result.final_scores, [0.5, 1.0, 0.375], atol=1e-6)
        np.testing.assert_allclose(
            result.standard_radial_values, [2.0, 1.0, 8.0 / 3.0], atol=1e-6
        )

    def test_super_efficiency(self):
        result = RadialModel(
            orientation="output", returns_to_scale="crs", score_mode="super"
        ).solve(make_ccr_data())
        np.testing.assert_allclose(result.final_scores, [0.5, 2.0, 0.375], atol=1e-6)
        self.assertAlmostEqual(result.super_radial_values[1], 0.5, places=6)


class BCCSuperEfficiencyTest(unittest.TestCase):
    def test_all_dmus_are_vrs_efficient(self):
        result = RadialModel(
            orientation="input", returns_to_scale="vrs", score_mode="standard"
        ).solve(make_bcc_data())
        np.testing.assert_allclose(result.standard_scores, [1.0, 1.0, 1.0], atol=1e-6)

    def test_super_efficiency_and_infeasible_case(self):
        result = RadialModel(
            orientation="input", returns_to_scale="vrs", score_mode="super"
        ).solve(make_bcc_data())
        np.testing.assert_allclose(
            result.final_scores, [1.5, 4.0 / 3.0, 1.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.super_feasible, [True, True, False])
        self.assertTrue(np.isnan(result.super_efficiency_scores[2]))
        np.testing.assert_array_equal(result.ranks, [1, 2, 3])
        self.assertTrue(any("不可行" in note for note in result.notes))

    def test_bcc_scores_not_below_ccr(self):
        ccr = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(make_bcc_data())
        bcc = RadialModel(
            orientation="input", returns_to_scale="vrs", score_mode="standard"
        ).solve(make_bcc_data())
        self.assertTrue(np.all(bcc.standard_scores >= ccr.standard_scores - 1e-6))


class InvarianceTest(unittest.TestCase):
    def test_scaling_inputs_and_outputs_keeps_scores(self):
        data = make_ccr_data()
        scaled = DEAData(
            ["A", "B", "C"],
            data.input_matrix * 7.0,
            data.desirable_output_matrix * 3.0,
        )
        model = RadialModel(orientation="input", returns_to_scale="crs", score_mode="super")
        original = model.solve(data)
        rescaled = model.solve(scaled)
        np.testing.assert_allclose(
            rescaled.final_scores, original.final_scores, atol=1e-6
        )

    def test_permuting_dmus_permutes_scores(self):
        data = make_ccr_data()
        permuted = DEAData(
            ["C", "A", "B"],
            data.input_matrix[:, [2, 0, 1]],
            data.desirable_output_matrix[:, [2, 0, 1]],
        )
        model = RadialModel(orientation="input", returns_to_scale="crs", score_mode="super")
        original = model.solve(data)
        permuted_result = model.solve(permuted)
        np.testing.assert_allclose(
            permuted_result.final_scores, original.final_scores[[2, 0, 1]], atol=1e-6
        )

    def test_undesirable_outputs_are_treated_as_inputs(self):
        data = make_ccr_data()
        undesirable_outputs = np.array([[1.0, 4.0, 3.0]])
        with_undesirable = DEAData(
            ["A", "B", "C"],
            data.input_matrix,
            data.desirable_output_matrix,
            undesirable_output_matrix=undesirable_outputs,
        )
        explicitly_stacked = DEAData(
            ["A", "B", "C"],
            np.vstack([data.input_matrix, undesirable_outputs]),
            data.desirable_output_matrix,
        )
        model = RadialModel(orientation="input", returns_to_scale="crs", score_mode="standard")
        with_bad_output = model.solve(with_undesirable)
        stacked = model.solve(explicitly_stacked)
        np.testing.assert_allclose(
            with_bad_output.standard_scores, stacked.standard_scores, atol=1e-6
        )


class ReportTest(unittest.TestCase):
    COLUMN_NAMES = ColumnNames(input_columns=("x",), desirable_output_columns=("y",))

    def test_standard_mode_does_not_report_super_infeasibility(self):
        result = RadialModel(
            orientation="input", returns_to_scale="vrs", score_mode="standard"
        ).solve(make_bcc_data())
        report = result.render_report(self.COLUMN_NAMES)
        self.assertNotIn("不可行", report)

    def test_super_mode_reports_infeasible_dmu(self):
        result = RadialModel(
            orientation="input", returns_to_scale="vrs", score_mode="super"
        ).solve(make_bcc_data())
        report = result.render_report(self.COLUMN_NAMES)
        self.assertIn("不可行", report)


class ValidationTest(unittest.TestCase):
    def test_invalid_orientation(self):
        with self.assertRaises(ValueError):
            RadialModel(orientation="sideways")

    def test_super_requires_at_least_two_dmus(self):
        data = DEAData(["A"], np.array([[1.0]]), np.array([[1.0]]))
        with self.assertRaises(ValueError):
            RadialModel(score_mode="super").solve(data)


if __name__ == "__main__":
    unittest.main()
