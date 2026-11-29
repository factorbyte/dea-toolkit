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

SAMPLE_COLUMN_ARGUMENTS = [
    "sample_data.csv",
    "--dmu-columns", "城市代码", "年份",
    "--input-columns", "资本投入", "劳动投入",
    "--desirable-output-columns", "GDP", "财政收入",
    "--undesirable-output-columns", "工业废水排放量",
]

STDOUT_CASES = [
    ("super_sbm_demo_crs_super.txt", ["super_sbm.py", "--demo"]),
    ("super_sbm_demo_vrs_super.txt",
     ["super_sbm.py", "--demo", "--returns-to-scale", "vrs"]),
    ("super_sbm_demo_crs_standard.txt",
     ["super_sbm.py", "--demo", "--score-mode", "standard"]),
    ("super_sbm_sample_crs_super.txt", ["super_sbm.py", *SAMPLE_COLUMN_ARGUMENTS]),
]


def run_super_sbm(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """以 UTF-8 输出运行 super_sbm.py。"""
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT_DIRECTORY,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=True,
    )


def main() -> int:
    """生成全部 stdout 与 CSV 基线。"""
    GOLDEN_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for file_name, arguments in STDOUT_CASES:
        completed = run_super_sbm(arguments)
        normalized_stdout = completed.stdout.replace("\r\n", "\n")
        (GOLDEN_DIRECTORY / file_name).write_text(
            normalized_stdout, encoding="utf-8", newline="\n"
        )
        print(f"已生成 {file_name}")

    csv_path = GOLDEN_DIRECTORY / "super_sbm_sample_results.csv"
    run_super_sbm(["super_sbm.py", *SAMPLE_COLUMN_ARGUMENTS,
                   "--result-file", str(csv_path)])
    print(f"已生成 {csv_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
