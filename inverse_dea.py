#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""反推型 Inverse DEA：给定产出目标，求最小径向投入。

模型（投入导向，CRS/VRS）：
    min α
    s.t. X·λ ≤ α·x_o
         Y·λ ≥ f·y_o
         λ ≥ 0（VRS 加 Σλ = 1）
         α ≥ 0
其中 f 为目标产出倍数（TARGET_OUTPUT_FACTOR），α 为所需投入相对原投入的比例；
所需投入为 α·x_o。该模型采用比例投入调整，是 Inverse DEA 的径向简化版本。

当前不处理非期望产出；若数据含非期望产出列，报表会提示忽略。

结构：
  - 顶部【用户配置区】：数据路径、目标产出倍数与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - InverseDEAModel  反推模型；
  - InverseDEAResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python inverse_dea.py                    # 使用文件顶部配置区
  python inverse_dea.py --demo --factor 1.1
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = []          # Inverse DEA 当前不处理非期望产出

TARGET_OUTPUT_FACTOR = 1.1   # 目标产出 = 原产出 × f
RETURNS_TO_SCALE = "crs"     # "crs" 或 "vrs"
RESULT_FILE = None           # 结果 CSV 输出路径；None 表示不导出
# ==========================================================================

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from dea_core import (
    ColumnNames,
    DataCommandLine,
    DataSettings,
    DEAData,
    SCORE_DECIMALS,
    format_table,
    round_score,
    solve_linear_program,
    write_csv_records,
)

DATA_COMMAND_LINE = DataCommandLine(
    settings=DataSettings(
        data_file=DATA_FILE,
        excel_sheet=EXCEL_SHEET,
        dmu_columns=tuple(DMU_COLUMNS),
        input_columns=tuple(INPUT_COLUMNS),
        desirable_output_columns=tuple(DESIRABLE_OUTPUT_COLUMNS),
        undesirable_output_columns=tuple(UNDESIRABLE_OUTPUT_COLUMNS),
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class InverseDEAResult:
    """Inverse DEA 结果。"""

    dmu_names: list[str]
    target_output_factor: float
    input_multipliers: np.ndarray
    required_inputs: np.ndarray
    feasible_mask: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            record: dict[str, object] = {
                "dmu": dmu_name,
                "target_output_factor": self.target_output_factor,
                "input_multiplier": (
                    None if not self.feasible_mask[dmu_index]
                    else round_score(self.input_multipliers[dmu_index])
                ),
                "feasible": int(self.feasible_mask[dmu_index]),
            }
            for input_index, name in enumerate(column_names.input_columns):
                record[f"required_input_{name}"] = (
                    None if not self.feasible_mask[dmu_index]
                    else round_score(self.required_inputs[dmu_index, input_index])
                )
            records.append(record)
        return records

    def write_csv(self, path: str, column_names: ColumnNames) -> None:
        """写出 UTF-8-BOM 编码的结果 CSV。"""
        write_csv_records(path, self.to_records(column_names))

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。"""
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        report_lines = [
            f"模型: Inverse DEA（比例投入反推） | {returns_to_scale_description} | "
            f"目标产出倍数 f={self.target_output_factor}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"投入: {'、'.join(column_names.input_columns)} | "
            f"目标产出: {'、'.join(column_names.desirable_output_columns)} × f"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            if self.feasible_mask[dmu_index]:
                multiplier = round_score(self.input_multipliers[dmu_index])
                table_rows.append([
                    dmu_name,
                    f"{multiplier:.{SCORE_DECIMALS}f}",
                    f"{self.target_output_factor:.{SCORE_DECIMALS}f}",
                ])
            else:
                table_rows.append([dmu_name, "-", "-"])
        report_lines.append(format_table(
            ["DMU", "投入倍数 α", "目标产出倍数 f"], table_rows
        ))
        report_lines.append("")
        report_lines.append(
            "说明: 所需投入 = α × 原投入；当前采用比例投入调整，"
            "不是逐项非比例反推"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class InverseDEAModel:
    """Inverse DEA 求解器（比例投入）。

    参数:
        target_output_factor: 目标产出倍数 f（>0）
        returns_to_scale: "crs" 或 "vrs"
    """

    def __init__(self, target_output_factor: float = 1.1,
                 returns_to_scale: str = "crs") -> None:
        if target_output_factor <= 0:
            raise ValueError("target_output_factor 必须为正数")
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        self.target_output_factor = float(target_output_factor)
        self.returns_to_scale = returns_to_scale

    def solve(self, data: DEAData) -> InverseDEAResult:
        """对所有 DMU 求目标产出下的最小比例投入。"""
        X = data.input_matrix
        Y = data.desirable_output_matrix
        n_dmus = X.shape[1]
        n_inputs = X.shape[0]
        multipliers = np.full(n_dmus, np.nan)
        required_inputs = np.full((n_dmus, n_inputs), np.nan)
        feasible_mask = np.zeros(n_dmus, dtype=bool)
        notes: list[str] = []
        if data.undesirable_output_matrix.shape[0]:
            notes.append("Inverse DEA 暂未纳入非期望产出；当前期非期望产出已被忽略")

        for dmu_index in range(n_dmus):
            success, multiplier = self._solve_dmu(X, Y, dmu_index)
            if not success:
                notes.append(f"DMU '{data.dmu_names[dmu_index]}' 的目标产出不可行")
                continue
            feasible_mask[dmu_index] = True
            multipliers[dmu_index] = multiplier
            required_inputs[dmu_index] = multiplier * X[:, dmu_index]

        return InverseDEAResult(
            dmu_names=data.dmu_names,
            target_output_factor=self.target_output_factor,
            input_multipliers=multipliers,
            required_inputs=required_inputs,
            feasible_mask=feasible_mask,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _solve_dmu(self, X: np.ndarray, Y: np.ndarray,
                   dmu_index: int) -> tuple[bool, float]:
        """求解单个 DMU 的 min α 反推模型。"""
        n_inputs, n_dmus = X.shape
        n_outputs = Y.shape[0]
        n_variables = n_dmus + 1
        alpha_column = n_dmus
        x_o = X[:, dmu_index]
        y_o = Y[:, dmu_index]

        objective = np.zeros(n_variables)
        objective[alpha_column] = 1.0
        inequality_matrix = np.zeros((n_inputs + n_outputs, n_variables))
        inequality_matrix[:n_inputs, :n_dmus] = X
        inequality_matrix[:n_inputs, alpha_column] = -x_o
        inequality_matrix[n_inputs:, :n_dmus] = -Y
        inequality_rhs = np.zeros(n_inputs + n_outputs)
        inequality_rhs[n_inputs:] = -self.target_output_factor * y_o

        equality_matrix = None
        equality_rhs = None
        if self.returns_to_scale == "vrs":
            equality_matrix = np.zeros((1, n_variables))
            equality_matrix[0, :n_dmus] = 1.0
            equality_rhs = np.array([1.0])

        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"Inverse DEA 求解失败（第 {dmu_index + 1} 个 DMU）",
            require_success=False,
        )
        if not solution.success:
            return False, np.nan
        return True, float(solution.x[alpha_column])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    target_output_factor: float
    returns_to_scale: str
    result_file: str | None
    source_description: str


class CommandLineApplication:
    """命令行应用入口。"""

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """执行一次完整流程。"""
        argument_parser = cls._create_argument_parser()
        arguments = argument_parser.parse_args(argv)
        try:
            prepared_run = cls._prepare_run(arguments)
            model = InverseDEAModel(
                target_output_factor=prepared_run.target_output_factor,
                returns_to_scale=prepared_run.returns_to_scale,
            )
            result = model.solve(prepared_run.data)
        except (ValueError, RuntimeError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1

        print(result.render_report(
            prepared_run.column_names,
            source_description=prepared_run.source_description,
        ))
        if prepared_run.result_file:
            try:
                result.write_csv(prepared_run.result_file, prepared_run.column_names)
            except OSError as exc:
                print(f"错误: 无法写入 {prepared_run.result_file}: {exc}", file=sys.stderr)
                return 1
            print(f"\n结果已写入: {prepared_run.result_file}")
        return 0

    @classmethod
    def _create_argument_parser(cls) -> argparse.ArgumentParser:
        """构造命令行参数解析器。"""
        argument_parser = argparse.ArgumentParser(
            description="Inverse DEA：给定产出目标求最小比例投入；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python inverse_dea.py --demo --factor 1.1\n"
                "  python inverse_dea.py data.xlsx --factor 1.2 --returns-to-scale vrs\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--factor", type=float, default=None,
                                     help="目标产出倍数；缺省用 TARGET_OUTPUT_FACTOR")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        target_output_factor = (
            arguments.factor if arguments.factor is not None else TARGET_OUTPUT_FACTOR
        )
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            target_output_factor=target_output_factor,
            returns_to_scale=returns_to_scale,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
