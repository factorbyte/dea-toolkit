#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""弱可处置性方向距离函数（Weak-Disposability DDF）脚本。

模型：
    max β
    s.t. Xλ + β·x_o ≤ x_o
         Yλ - β·y_o ≥ y_o
         Bλ + β·b_o = b_o
         λ ≥ 0（VRS 加 Σλ = 1）
         β ≥ 0
其中非期望产出使用等式约束（弱可处置）：投影 (1-β)b_o，不能自由处置减少，
β 同时表示投入收缩、期望产出扩张与非期望产出缩减的比例。

与 `directional_distance.py` 的强可处置版本不同：该脚本把非期望产出作为
独立产出块处理，适合需要弱可处置性假设的环境效率分析。

结构：
  - 顶部【用户配置区】：数据路径、规模报酬与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - WeakDisposabilityDDFModel  求解；
  - WeakDisposabilityDDFResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python weak_disposability_ddf.py              # 使用文件顶部配置区
  python weak_disposability_ddf.py --demo       # 内置 4 城市 × 3 年示例
  python weak_disposability_ddf.py 数据.xlsx --returns-to-scale vrs
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

RETURNS_TO_SCALE = "crs"     # "crs"=规模报酬不变，"vrs"=规模报酬可变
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
    EFFICIENCY_TOLERANCE,
    SCORE_DECIMALS,
    assign_ranks_with_ties,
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
class WeakDisposabilityDDFResult:
    """弱可处置性 DDF 的结果。"""

    dmu_names: list[str]
    directional_distances: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    input_slacks: np.ndarray
    desirable_output_slacks: np.ndarray
    undesirable_output_slacks: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            record: dict[str, object] = {
                "dmu": dmu_name,
                "directional_distance": round_score(
                    self.directional_distances[dmu_index]
                ),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            }
            for indicator_index, column_name in enumerate(column_names.input_columns):
                record[f"input_slack_{column_name}"] = round_score(
                    self.input_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(
                    column_names.desirable_output_columns):
                record[f"desirable_output_slack_{column_name}"] = round_score(
                    self.desirable_output_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(
                    column_names.undesirable_output_columns):
                record[f"undesirable_output_slack_{column_name}"] = round_score(
                    self.undesirable_output_slacks[dmu_index, indicator_index]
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
            f"模型: 弱可处置性 DDF（Weak Disposability） | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{'、'.join(column_names.undesirable_output_columns)}]"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            beta = round_score(self.directional_distances[dmu_index])
            table_rows.append([
                dmu_name,
                f"{beta:.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(["DMU", "方向距离 β（0 为有效）", "排名"], table_rows))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU（β = 0）共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 非期望产出采用等式弱可处置约束，不能自由处置减少；β 越大越无效"
        )
        average_beta = round_score(float(np.mean(self.directional_distances)))
        report_lines.append(
            f"平均方向距离 β: {average_beta:.{SCORE_DECIMALS}f}"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class WeakDisposabilityDDFModel:
    """弱可处置性 DDF 求解器。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定 β = 0 的容差
    """

    def __init__(self, returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> WeakDisposabilityDDFResult:
        """求解全部 DMU 的弱可处置性 DDF。

        处理逻辑：逐个 DMU 求解方向 g=(x_o, y_o, b_o) 的 DDF LP，
        非期望产出使用等式弱可处置约束，汇总 β、排名与投影松弛。

        参数:
            data: 已完成 IO 校验且至少含一个非期望产出的 DEAData。

        返回:
            WeakDisposabilityDDFResult。

        副作用:
            无；共求解 n 个线性规划。
        """
        n_dmus = data.input_matrix.shape[1]
        if data.undesirable_output_matrix.shape[0] == 0:
            raise ValueError("弱可处置性 DDF 至少需要 1 个非期望产出列")
        betas = np.empty(n_dmus)
        input_slacks = np.empty((n_dmus, data.input_matrix.shape[0]))
        desirable_slacks = np.empty(
            (n_dmus, data.desirable_output_matrix.shape[0])
        )
        undesirable_slacks = np.zeros(
            (n_dmus, data.undesirable_output_matrix.shape[0])
        )
        for dmu_index in range(n_dmus):
            beta, slacks_in, slacks_good = self._solve_directional(
                data, dmu_index
            )
            betas[dmu_index] = beta
            input_slacks[dmu_index] = slacks_in
            desirable_slacks[dmu_index] = slacks_good

        efficiency_mask = np.asarray(betas <= self.efficiency_tolerance, dtype=bool)
        return WeakDisposabilityDDFResult(
            dmu_names=data.dmu_names,
            directional_distances=betas,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(-betas),
            input_slacks=input_slacks,
            desirable_output_slacks=desirable_slacks,
            undesirable_output_slacks=undesirable_slacks,
            returns_to_scale=self.returns_to_scale,
            notes=[],
        )

    def _solve_directional(self, data: DEAData, dmu_index: int
                           ) -> tuple[float, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的弱可处置性 DDF 线性规划。

        返回:
            (β, 投入松弛, 期望产出松弛)；非期望产出松弛由等式约束恒为 0。
        副作用:
            无；求解一个线性规划。
        """
        X = data.input_matrix
        Y = data.desirable_output_matrix
        B = data.undesirable_output_matrix
        n_dmus = X.shape[1]
        m = X.shape[0]
        s = Y.shape[0]
        b = B.shape[0]
        x_o = X[:, dmu_index]
        y_o = Y[:, dmu_index]
        b_o = B[:, dmu_index]

        n_variables = n_dmus + 1
        beta_column = n_dmus
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[beta_column] = -1.0

        n_inequalities = m + s
        inequality_matrix = np.zeros((n_inequalities + b, n_variables))
        inequality_rhs = np.zeros(n_inequalities + b)
        inequality_matrix[:m, :n_dmus] = X
        inequality_matrix[:m, beta_column] = x_o
        inequality_rhs[:m] = x_o

        good_rows = slice(m, m + s)
        inequality_matrix[good_rows, :n_dmus] = -Y
        inequality_matrix[good_rows, beta_column] = y_o
        inequality_rhs[good_rows] = -y_o

        bad_rows = slice(m + s, m + s + b)
        inequality_matrix[bad_rows, :n_dmus] = B
        inequality_matrix[bad_rows, beta_column] = b_o
        equality_rhs = b_o
        equality_matrix = inequality_matrix[bad_rows]
        equality_matrix_rhs = equality_rhs
        inequality_matrix = inequality_matrix[:n_inequalities]
        inequality_rhs = inequality_rhs[:n_inequalities]

        is_vrs = self.returns_to_scale == "vrs"
        if is_vrs:
            equality_matrix = np.vstack([equality_matrix, np.zeros((1, n_variables))])
            equality_matrix_rhs = np.concatenate([equality_matrix_rhs, [1.0]])
            equality_matrix[-1, :n_dmus] = 1.0

        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_matrix_rhs,
            error_context=f"弱可处置性 DDF 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        beta = float(solution.x[beta_column])
        lambdas = solution.x[:n_dmus]
        input_slacks = x_o - X @ lambdas - beta * x_o
        good_slacks = Y @ lambdas - beta * y_o - y_o
        return beta, np.maximum(input_slacks, 0.0), np.maximum(good_slacks, 0.0)


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    returns_to_scale: str
    efficiency_tolerance: float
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
            model = WeakDisposabilityDDFModel(
                returns_to_scale=prepared_run.returns_to_scale,
                efficiency_tolerance=prepared_run.efficiency_tolerance,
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
            description="弱可处置性方向距离函数（Weak Disposability DDF）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python weak_disposability_ddf.py\n"
                "  python weak_disposability_ddf.py --demo --returns-to-scale vrs\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定 β = 0 的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
