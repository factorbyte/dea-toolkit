#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 super_sbm.py 的 golden 基线输出。

仅在确认要更新既有输出基线时手动运行：
    python tests/generate_goldens.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parents[1]
GOLDEN_DIRECTORY = ROOT_DIRECTORY / "tests" / "golden"

SAMPLE_DATA_ARGUMENTS = [
    "sample_data.csv",
    "--dmu-columns", "城市代码", "年份",
    "--input-columns", "资本投入", "劳动投入",
    "--desirable-output-columns", "GDP", "财政收入",
    "--undesirable-output-columns", "工业废水排放量",
]

STDOUT_GOLDEN_CASES = [
    ("super_sbm_demo_crs_super.txt", ["super_sbm.py", "--demo"]),
    ("super_sbm_demo_vrs_super.txt",
     ["super_sbm.py", "--demo", "--returns-to-scale", "vrs"]),
    ("super_sbm_demo_crs_standard.txt",
     ["super_sbm.py", "--demo", "--score-mode", "standard"]),
    ("super_sbm_sample_crs_super.txt", ["super_sbm.py", *SAMPLE_DATA_ARGUMENTS]),
]


class GoldenBaselineGenerator:
    """生成 super_sbm.py 的 stdout 与 CSV golden 基线。"""

    def __init__(self, root_directory: Path = ROOT_DIRECTORY,
                 golden_directory: Path = GOLDEN_DIRECTORY) -> None:
        self.root_directory = root_directory
        self.golden_directory = golden_directory

    def generate(self) -> None:
        """写出全部基线文件。"""
        self.golden_directory.mkdir(parents=True, exist_ok=True)
        for file_name, arguments in STDOUT_GOLDEN_CASES:
            completed = self._run_super_sbm(arguments)
            normalized_stdout = completed.stdout.replace("\r\n", "\n")
            (self.golden_directory / file_name).write_text(
                normalized_stdout, encoding="utf-8", newline="\n"
            )
            print(f"已生成 {file_name}")

        csv_path = self.golden_directory / "super_sbm_sample_results.csv"
        self._run_super_sbm(
            ["super_sbm.py", *SAMPLE_DATA_ARGUMENTS, "--result-file", str(csv_path)]
        )
        print(f"已生成 {csv_path.name}")

    def _run_super_sbm(self, arguments: list[str]) -> subprocess.CompletedProcess[str]:
        """以 UTF-8 输出运行 super_sbm.py。"""
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUTF8"] = "1"
        return subprocess.run(
            [sys.executable, *arguments],
            cwd=self.root_directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            check=True,
        )


def main() -> int:
    """生成全部 stdout 与 CSV 基线。"""
    GoldenBaselineGenerator().generate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
