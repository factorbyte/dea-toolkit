#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""By-production（副产品）DEA：运营效率与环境效率分开建模。

模型（Murty–Russell 思路）：
  T1（期望产出子技术）：全部投入 X → 期望产出 Y，投入导向径向效率 θ1；
  T2（残余生成子技术，简化版）：在污染性投入不扩张的约束下，
        最小化非期望产出比率 θ2：
        min θ2
        s.t. P·μ ≤ p_o
             B·μ ≤ θ2·b_o
             Σμ = 1（VRS）
             μ, θ2 ≥ 0
  综合效率 = (θ1 + θ2) / 2。

当前使用两个子技术各自独立的强度变量（未加共同投入投影约束），
污染性投入由配置区 `POLLUTING_INPUT_COLUMNS` 指定。这是 By-production
思想的简化实现，不是 Murty–Russell 原始模型的完整形式。

结构：
  - 顶部【用户配置区】：数据路径、污染性投入与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - ByProductionModel  两个子技术求解；
  - ByProductionResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python by_production.py                    # 使用文件顶部配置区
  python by_production.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
POLLUTING_INPUT_COLUMNS = ["资本投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

RETURNS_TO_SCALE = "vrs"     # "crs" 或 "vrs"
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
class ByProductionResult:
    """By-production 结果。"""

    dmu_names: list[str]
    operational_scores: np.ndarray
    environmental_scores: np.ndarray
    overall_scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "operational_score": round_score(self.operational_scores[dmu_index]),
                "environmental_score": round_score(
                    self.environmental_scores[dmu_index]
                ),
                "overall_score": round_score(self.overall_scores[dmu_index]),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            })
        return records

    def write_csv(self, path: str) -> None:
        """写出 UTF-8-BOM 编码的结果 CSV。"""
        write_csv_records(path, self.to_records())

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。"""
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        report_lines = [
            f"模型: By-production DEA | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"投入: {'、'.join(column_names.input_columns)} | "
            f"污染性投入: 见配置区 POLLUTING_INPUT_COLUMNS | "
            f"期望产出: {'、'.join(column_names.desirable_output_columns)} | "
            f"非期望产出: {'、'.join(column_names.undesirable_output_columns)}"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            table_rows.append([
                dmu_name,
                f"{round_score(self.operational_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.environmental_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.overall_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(
            ["DMU", "运营效率", "环境效率", "综合效率", "排名"], table_rows
        ))
        report_lines.append("")
        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"综合有效 DMU 共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append("说明: 综合效率 = (运营效率 + 环境效率) / 2")
        return "\n".join(report_lines)


class ByProductionModel:
    """By-production DEA 求解器。

    参数:
        polluting_input_indices: 污染性投入在 INPUT_COLUMNS 中的下标
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定综合有效性的容差
    """

    def __init__(self, polluting_input_indices: Sequence[int],
                 returns_to_scale: str = "vrs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if not polluting_input_indices:
            raise ValueError("By-production 需要至少一个污染性投入")
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.polluting_input_indices = list(polluting_input_indices)
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> ByProductionResult:
        """求解运营效率、环境效率与综合效率。"""
        if data.undesirable_output_matrix.shape[0] == 0:
            raise ValueError("By-production 至少需要 1 个非期望产出列")
        if any(
            index < 0 or index >= data.input_matrix.shape[0]
            for index in self.polluting_input_indices
        ):
            raise ValueError("污染性投入下标超出投入矩阵范围")
        X = data.input_matrix
        Y = data.desirable_output_matrix
        B = data.undesirable_output_matrix
        P = X[self.polluting_input_indices]
        n_dmus = X.shape[1]
        operational = np.empty(n_dmus)
        environmental = np.empty(n_dmus)
        for dmu_index in range(n_dmus):
            operational[dmu_index] = self._operational_score(X, Y, dmu_index)
            environmental[dmu_index] = self._environmental_score(P, B, dmu_index)
        overall = 0.5 * (operational + environmental)
        efficiency_mask = np.asarray(
            overall >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return ByProductionResult(
            dmu_names=data.dmu_names,
            operational_scores=operational,
            environmental_scores=environmental,
            overall_scores=overall,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(overall),
            returns_to_scale=self.returns_to_scale,
            notes=[],
        )

    def _operational_score(self, X: np.ndarray, Y: np.ndarray,
                           dmu_index: int) -> float:
        """T1：投入导向径向效率。"""
        n_inputs, n_dmus = X.shape
        n_outputs = Y.shape[0]
        n_variables = n_dmus + 1
        theta_column = n_dmus
        objective = np.zeros(n_variables)
        objective[theta_column] = 1.0
        inequality = np.zeros((n_inputs + n_outputs, n_variables))
        inequality[:n_inputs, :n_dmus] = X
        inequality[:n_inputs, theta_column] = -X[:, dmu_index]
        inequality[n_inputs:, :n_dmus] = -Y
        rhs = np.zeros(n_inputs + n_outputs)
        rhs[n_inputs:] = -Y[:, dmu_index]
        equality_matrix, equality_rhs = self._convexity(n_variables, n_dmus)
        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality, inequality_rhs=rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"By-production 运营效率求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return float(solution.x[theta_column])

    def _environmental_score(self, P: np.ndarray, B: np.ndarray,
                             dmu_index: int) -> float:
        """T2（简化）：污染性投入不扩张下最小化非期望产出比率。"""
        n_polluting, n_dmus = P.shape
        n_bad = B.shape[0]
        n_variables = n_dmus + 1
        theta_column = n_dmus
        objective = np.zeros(n_variables)
        objective[theta_column] = 1.0
        n_constraints = n_polluting + n_bad
        inequality = np.zeros((n_constraints, n_variables))
        inequality[:n_polluting, :n_dmus] = P
        inequality[n_polluting:, :n_dmus] = B
        inequality[n_polluting:, theta_column] = -B[:, dmu_index]
        inequality_rhs = np.zeros(n_constraints)
        inequality_rhs[:n_polluting] = P[:, dmu_index]
        equality_matrix, equality_rhs = self._convexity(n_variables, n_dmus)
        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"By-production 环境效率求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return float(solution.x[theta_column])

    def _convexity(self, n_variables: int, n_dmus: int
                   ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """构造 VRS 凸性约束。"""
        if self.returns_to_scale == "crs":
            return None, None
        equality = np.zeros((1, n_variables))
        equality[0, :n_dmus] = 1.0
        return equality, np.array([1.0])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    polluting_input_indices: list[int]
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
            model = ByProductionModel(
                prepared_run.polluting_input_indices,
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
                result.write_csv(prepared_run.result_file)
            except OSError as exc:
                print(f"错误: 无法写入 {prepared_run.result_file}: {exc}", file=sys.stderr)
                return 1
            print(f"\n结果已写入: {prepared_run.result_file}")
        return 0

    @classmethod
    def _create_argument_parser(cls) -> argparse.ArgumentParser:
        """构造命令行参数解析器。"""
        argument_parser = argparse.ArgumentParser(
            description="By-production DEA（运营效率 + 环境效率）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python by_production.py --demo\n"
                "  python by_production.py data.xlsx --polluting-input-columns 资本投入\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--polluting-input-columns", nargs="+",
                                     metavar="列名", default=None,
                                     help="污染性投入列；缺省用 POLLUTING_INPUT_COLUMNS")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        polluting_names = (
            arguments.polluting_input_columns
            if arguments.polluting_input_columns is not None
            else POLLUTING_INPUT_COLUMNS
        )
        input_columns = list(prepared_data.column_names.input_columns)
        try:
            polluting_indices = [input_columns.index(name) for name in polluting_names]
        except ValueError as exc:
            raise ValueError(f"污染性投入列不在投入列中: {exc}") from exc
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            polluting_input_indices=polluting_indices,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
