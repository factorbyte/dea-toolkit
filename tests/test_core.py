#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dea_core 数据读取、校验与通用工具的单元测试。"""

import argparse
import csv
import os
import tempfile
import unittest

import numpy as np
from openpyxl import Workbook

from dea_core import (
    ColumnNames,
    DataCommandLine,
    DataSettings,
    DEAData,
    assign_ranks_with_ties,
    format_table,
    round_score,
    solve_linear_program,
    write_csv_records,
)


class DEADataValidationTest(unittest.TestCase):
    def test_dmu_count_must_match(self):
        with self.assertRaises(ValueError):
            DEAData(["A", "B"], np.array([[1.0, 2.0]]), np.array([[1.0]]))

    def test_non_positive_values_rejected(self):
        with self.assertRaises(ValueError):
            DEAData(["A"], np.array([[0.0]]), np.array([[1.0]]))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            DEAData(["A", "A"], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))

    def test_empty_names_rejected(self):
        with self.assertRaises(ValueError):
            DEAData(["A", " "], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))

    def test_empty_undesirable_matrix_shape(self):
        data = DEAData(["A", "B"], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))
        self.assertEqual(data.undesirable_output_matrix.shape, (0, 2))


class DEADataFileTest(unittest.TestCase):
    COLUMN_NAMES = ColumnNames(
        dmu_columns=("城市代码", "年份"),
        input_columns=("资本投入",),
        desirable_output_columns=("GDP",),
        undesirable_output_columns=(),
    )

    def test_read_csv(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            path = os.path.join(temp_directory, "data.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as file_handle:
                writer = csv.writer(file_handle)
                writer.writerow(["城市代码", "年份", "资本投入", "GDP"])
                writer.writerow(["110000", "2021", "10", "20"])
                writer.writerow(["120000", "2022", "20", "30"])
            data = DEAData.from_file(path, 0, self.COLUMN_NAMES)
        self.assertEqual(data.dmu_names, ["110000-2021", "120000-2022"])
        np.testing.assert_allclose(data.input_matrix, [[10.0, 20.0]])
        np.testing.assert_allclose(data.desirable_output_matrix, [[20.0, 30.0]])

    def test_read_panel_metadata(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            path = os.path.join(temp_directory, "panel.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as file_handle:
                writer = csv.writer(file_handle)
                writer.writerow([
                    "城市代码", "年份", "区域", "资本投入", "GDP",
                    "资本存量", "工业增加值", "产业结构"
                ])
                writer.writerow([
                    "110000", "2021", "北部", "10", "20", "100", "30", "0.5"
                ])
                writer.writerow([
                    "310000", "2022", "南部", "20", "30", "200", "40", "0.6"
                ])
            column_names = ColumnNames(
                dmu_columns=("城市代码", "年份"),
                input_columns=("资本投入",),
                desirable_output_columns=("GDP",),
                intermediate_columns=("工业增加值",),
                environment_columns=("产业结构",),
                period_column="年份",
                entity_columns=("城市代码",),
                group_column="区域",
                good_carry_over_columns=("资本存量",),
            )
            data = DEAData.from_file(path, 0, column_names)
        self.assertEqual(data.periods, ["2021", "2022"])
        self.assertEqual(data.entities, ["110000", "310000"])
        self.assertEqual(data.groups, ["北部", "南部"])
        np.testing.assert_allclose(data.good_carry_over_matrix, [[100.0, 200.0]])
        np.testing.assert_allclose(data.intermediate_matrix, [[30.0, 40.0]])
        np.testing.assert_allclose(data.environment_matrix, [[0.5, 0.6]])

    def test_read_excel(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            path = os.path.join(temp_directory, "data.xlsx")
            workbook = Workbook()
            worksheet = workbook.active
            worksheet.append(["城市代码", "年份", "资本投入", "GDP"])
            worksheet.append(["110000", 2021, 10, 20])
            workbook.save(path)
            workbook.close()
            data = DEAData.from_file(path, 0, self.COLUMN_NAMES)
        self.assertEqual(data.dmu_names, ["110000-2021"])
        np.testing.assert_allclose(data.desirable_output_matrix, [[20.0]])


class DataCommandLineTest(unittest.TestCase):
    def test_demo_data_argument(self):
        command_line = DataCommandLine(
            settings=DataSettings(
                data_file="",
                excel_sheet=0,
                dmu_columns=(),
                input_columns=(),
                desirable_output_columns=(),
                undesirable_output_columns=(),
            ),
            script_directory=os.getcwd(),
        )
        argument_parser = argparse.ArgumentParser()
        command_line.add_arguments(argument_parser)
        arguments = argument_parser.parse_args(["--demo"])
        prepared_data = command_line.prepare(arguments)
        self.assertEqual(
            prepared_data.source_description, "内置示例（4 城市 × 3 年面板）"
        )
        self.assertEqual(prepared_data.data.input_matrix.shape, (2, 12))
        self.assertEqual(
            prepared_data.column_names.input_columns, ("资本投入", "劳动投入")
        )

    def test_data_file_argument(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            path = os.path.join(temp_directory, "data.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as file_handle:
                writer = csv.writer(file_handle)
                writer.writerow(["编号", "投入", "产出"])
                writer.writerow(["A", "1", "2"])
            command_line = DataCommandLine(
                settings=DataSettings(
                    data_file="",
                    excel_sheet=0,
                    dmu_columns=("编号",),
                    input_columns=("投入",),
                    desirable_output_columns=("产出",),
                    undesirable_output_columns=(),
                ),
                script_directory=temp_directory,
            )
            argument_parser = argparse.ArgumentParser()
            command_line.add_arguments(argument_parser)
            arguments = argument_parser.parse_args([path])
            prepared_data = command_line.prepare(arguments)
        self.assertEqual(prepared_data.data.dmu_names, ["A"])
        self.assertEqual(prepared_data.source_description, path)


class ScoreRankingTest(unittest.TestCase):
    def test_ranks_with_ties(self):
        ranks = assign_ranks_with_ties(np.array([1.0, 1.0, 0.5]))
        np.testing.assert_array_equal(ranks, [1, 1, 3])

    def test_near_equal_scores_are_tied_in_ranking(self):
        ranks = assign_ranks_with_ties(np.array([1.0000001, 1.0000002, 0.5]))
        np.testing.assert_array_equal(ranks, [1, 1, 3])

    def test_round_score_normalizes_negative_zero(self):
        self.assertEqual(round_score(-1e-9), 0.0)
        self.assertEqual(round_score(1.23456789), 1.234568)


class TableFormattingTest(unittest.TestCase):
    def test_format_table_contains_header_and_rows(self):
        table = format_table(["DMU", "得分"], [["A", "1.000000"]])
        lines = table.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("DMU", lines[0])
        self.assertIn("A", lines[2])


class CsvWritingTest(unittest.TestCase):
    def test_write_csv_records_uses_utf8_bom(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            path = os.path.join(temp_directory, "result.csv")
            write_csv_records(path, [{"dmu": "A", "score": 1.0}])
            with open(path, "rb") as file_handle:
                content = file_handle.read()
        self.assertTrue(content.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"dmu,score", content)


class SolveLinearProgramTest(unittest.TestCase):
    def test_infeasible_problem_raises_with_error_context(self):
        with self.assertRaises(RuntimeError) as raised:
            solve_linear_program(
                [1.0], inequality_matrix=[[1.0]], inequality_rhs=[-1.0],
                error_context="测试线性规划",
            )
        self.assertIn("测试线性规划", str(raised.exception))

    def test_infeasible_problem_can_be_inspected(self):
        solution = solve_linear_program(
            [1.0], inequality_matrix=[[1.0]], inequality_rhs=[-1.0],
            error_context="测试线性规划", require_success=False,
        )
        self.assertFalse(solution.success)

    def test_non_negative_bounds(self):
        solution = solve_linear_program(
            [-1.0], inequality_matrix=[[1.0]], inequality_rhs=[1.0],
            error_context="测试线性规划",
        )
        self.assertTrue(solution.success)
        self.assertAlmostEqual(solution.x[0], 1.0)
        self.assertAlmostEqual(solution.fun, -1.0)


if __name__ == "__main__":
    unittest.main()
