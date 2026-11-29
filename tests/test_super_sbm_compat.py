#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""super_sbm.py 重构前后的输出兼容性测试（golden 基线）。"""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parents[1]
GOLDEN_DIRECTORY = ROOT_DIRECTORY / "tests" / "golden"

SAMPLE_ARGUMENTS = [
    "sample_data.csv",
    "--dmu-columns", "城市代码", "年份",
    "--input-columns", "资本投入", "劳动投入",
    "--desirable-output-columns", "GDP", "财政收入",
    "--undesirable-output-columns", "工业废水排放量",
]


def run_super_sbm(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """在仓库根目录下以 UTF-8 输出运行 super_sbm.py。"""
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, str(ROOT_DIRECTORY / "super_sbm.py"), *arguments],
        cwd=ROOT_DIRECTORY,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )


class SuperSBMOutputCompatibilityTest(unittest.TestCase):
    def assert_stdout_matches_golden(self, golden_name: str, arguments: list[str]) -> None:
        completed = run_super_sbm(arguments)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        current_stdout = completed.stdout.replace("\r\n", "\n")
        golden_stdout = (GOLDEN_DIRECTORY / golden_name).read_text(
            encoding="utf-8"
        ).replace("\r\n", "\n")
        self.assertEqual(current_stdout, golden_stdout)

    def test_demo_crs_super(self):
        self.assert_stdout_matches_golden(
            "super_sbm_demo_crs_super.txt", ["--demo"]
        )

    def test_demo_vrs_super(self):
        self.assert_stdout_matches_golden(
            "super_sbm_demo_vrs_super.txt", ["--demo", "--returns-to-scale", "vrs"]
        )

    def test_demo_crs_standard(self):
        self.assert_stdout_matches_golden(
            "super_sbm_demo_crs_standard.txt", ["--demo", "--score-mode", "standard"]
        )

    def test_sample_data_stdout(self):
        self.assert_stdout_matches_golden(
            "super_sbm_sample_crs_super.txt", SAMPLE_ARGUMENTS
        )

    def test_sample_data_csv(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            result_path = Path(temp_directory) / "results.csv"
            completed = run_super_sbm(
                [*SAMPLE_ARGUMENTS, "--result-file", str(result_path)]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(result_path.read_bytes().startswith(b"\xef\xbb\xbf"))
            with open(result_path, encoding="utf-8-sig", newline="") as file_handle:
                current_rows = list(csv.DictReader(file_handle))

        with open(GOLDEN_DIRECTORY / "super_sbm_sample_results.csv",
                  encoding="utf-8-sig", newline="") as file_handle:
            golden_rows = list(csv.DictReader(file_handle))

        self.assertEqual(len(current_rows), len(golden_rows))
        self.assertEqual(list(current_rows[0].keys()), list(golden_rows[0].keys()))
        for current_row, golden_row in zip(current_rows, golden_rows):
            for key in golden_row:
                current_value = current_row[key]
                golden_value = golden_row[key]
                try:
                    self.assertAlmostEqual(
                        float(current_value), float(golden_value), places=9
                    )
                except (TypeError, ValueError):
                    self.assertEqual(current_value, golden_value)

    def test_help_lists_model_options(self):
        completed = run_super_sbm(["--help"])
        self.assertEqual(completed.returncode, 0)
        for option in ("--returns-to-scale", "--score-mode", "--result-file", "--demo"):
            self.assertIn(option, completed.stdout)


if __name__ == "__main__":
    unittest.main()
