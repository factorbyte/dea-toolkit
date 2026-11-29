#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""权重约束（Assurance Region）CCR 乘数模型。

对每个 DMU o：
    max Σ_r u_r·Y_ro
    s.t. Σ_i v_i·X_io = 1
         Σ_r u_r·Y_rj - Σ_i v_i·X_ij ≤ 0（所有 j）
         u, v ≥ 0
可选的保证域（Assurance Region）约束以第一项指标为基准：
    L_i ≤ v_i/v_1 ≤ U_i,  L_r ≤ u_r/u_1 ≤ U_r
分别加入
    v_i - U_i·v_1 ≤ 0,  L_i·v_1 - v_i ≤ 0
以及产出侧的同类约束。当前为 CRS 乘数模型，不处理非期望产出。

结构：
  - 顶部【用户配置区】：数据路径、权重比例上下界；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - WeightRestrictedModel  求解；
  - WeightRestrictedResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python weight_restricted_dea.py                    # 使用文件顶部配置区
  python weight_restricted_dea.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = []          # 权重约束模型当前不处理非期望产出

# 权重比例保证域：每项指标对应一个 None 或 (lower, upper)，相对第一项指标。
# 例如 [None, (0.5, 2.0)] 表示 v2/v1 ∈ [0.5, 2.0]；None 表示不限制。
INPUT_WEIGHT_BOUNDS = [None, (0.5, 2.0)]
OUTPUT_WEIGHT_BOUNDS = [None, (0.5, 2.0)]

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
class WeightRestrictedResult:
    """权重约束 CCR 结果。"""

    dmu_names: list[str]
    scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        return [
            {
                "dmu": dmu_name,
                "score": round_score(self.scores[index]),
                "efficient": int(self.efficiency_mask[index]),
                "rank": int(self.ranks[index]),
            }
            for index, dmu_name in enumerate(self.dmu_names)
        ]

    def write_csv(self, path: str) -> None:
        """写出 UTF-8-BOM 编码的结果 CSV。"""
        write_csv_records(path, self.to_records())

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。"""
        report_lines = ["模型: 权重约束 CCR（Assurance Region 乘数模型） | CRS"]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"投入: {'、'.join(column_names.input_columns)} | "
            f"期望产出: {'、'.join(column_names.desirable_output_columns)}"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = [
            [
                dmu_name,
                f"{round_score(self.scores[index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[index])),
            ]
            for index, dmu_name in enumerate(self.dmu_names)
        ]
        report_lines.append(format_table(["DMU", "得分", "排名"], table_rows))
        report_lines.append("")
        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU 共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 权重比例上下界以第一项指标为基准；当前为 CRS 乘数模型"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class WeightRestrictedModel:
    """权重约束 CCR 求解器。

    参数:
        input_weight_bounds: 每个投入的 (lower, upper) 比例界或 None
        output_weight_bounds: 每个产出的 (lower, upper) 比例界或 None
        efficiency_tolerance: 判定有效性的容差
    """

    def __init__(self, input_weight_bounds: Sequence[tuple[float, float] | None],
                 output_weight_bounds: Sequence[tuple[float, float] | None],
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.input_weight_bounds = list(input_weight_bounds)
        self.output_weight_bounds = list(output_weight_bounds)
        self.efficiency_tolerance = float(efficiency_tolerance)
        self._validate_bounds(self.input_weight_bounds, "投入权重界")
        self._validate_bounds(self.output_weight_bounds, "产出权重界")

    @staticmethod
    def _validate_bounds(bounds: Sequence[tuple[float, float] | None],
                         label: str) -> None:
        """校验比例界：非负且 lower ≤ upper。"""
        for lower_upper in bounds:
            if lower_upper is None:
                continue
            lower, upper = lower_upper
            if lower < 0 or upper < lower:
                raise ValueError(f"{label}必须满足 0 ≤ lower ≤ upper")

    def solve(self, data: DEAData) -> WeightRestrictedResult:
        """求解所有 DMU 的权重约束 CCR 模型。"""
        X = data.input_matrix
        Y = data.desirable_output_matrix
        n_dmus = X.shape[1]
        n_inputs = X.shape[0]
        n_outputs = Y.shape[0]
        if len(self.input_weight_bounds) != n_inputs:
            raise ValueError(
                f"投入权重界数量 ({len(self.input_weight_bounds)}) 与投入数 ({n_inputs}) 不一致"
            )
        if len(self.output_weight_bounds) != n_outputs:
            raise ValueError(
                f"产出权重界数量 ({len(self.output_weight_bounds)}) 与产出数 ({n_outputs}) 不一致"
            )

        scores = np.empty(n_dmus)
        notes: list[str] = []
        for dmu_index in range(n_dmus):
            scores[dmu_index] = self._solve_dmu(X, Y, dmu_index)
        efficiency_mask = np.asarray(
            scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        if data.undesirable_output_matrix.shape[0]:
            notes.append("权重约束模型暂未纳入非期望产出；当前期非期望产出已被忽略")
        return WeightRestrictedResult(
            dmu_names=data.dmu_names,
            scores=scores,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(scores),
            notes=notes,
        )

    def _solve_dmu(self, X: np.ndarray, Y: np.ndarray, dmu_index: int) -> float:
        """求解单个 DMU 的权重约束 CCR。"""
        n_inputs, n_dmus = X.shape
        n_outputs = Y.shape[0]
        n_variables = n_inputs + n_outputs
        v_slice = slice(0, n_inputs)
        u_slice = slice(n_inputs, n_variables)

        objective = np.zeros(n_variables)
        objective[u_slice] = -Y[:, dmu_index]
        equality_matrix = np.zeros((1, n_variables))
        equality_matrix[0, v_slice] = X[:, dmu_index]
        equality_rhs = np.array([1.0])
        inequality_rows = []
        inequality_rhs = []

        for dmu in range(n_dmus):
            row = np.zeros(n_variables)
            row[v_slice] = -X[:, dmu]
            row[u_slice] = Y[:, dmu]
            inequality_rows.append(row)
            inequality_rhs.append(0.0)

        self._append_assurance_rows(
            inequality_rows, inequality_rhs, self.input_weight_bounds,
            n_variables, offset=0,
        )
        self._append_assurance_rows(
            inequality_rows, inequality_rhs, self.output_weight_bounds,
            n_variables, offset=n_inputs,
        )

        solution = solve_linear_program(
            objective,
            inequality_matrix=np.asarray(inequality_rows),
            inequality_rhs=np.asarray(inequality_rhs),
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"权重约束 CCR 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return -float(solution.fun)

    @staticmethod
    def _append_assurance_rows(rows: list[np.ndarray], rhs: list[float],
                               bounds: Sequence[tuple[float, float] | None],
                               n_variables: int, offset: int) -> None:
        """添加相对第一项指标的上下界约束。"""
        if not bounds or (len(bounds) > 0 and all(bound is None for bound in bounds)):
            return
        base_index = offset
        for index, lower_upper in enumerate(bounds):
            if index == 0 or lower_upper is None:
                continue
            lower, upper = lower_upper
            variable_index = offset + index
            upper_row = np.zeros(n_variables)
            upper_row[variable_index] = 1.0
            upper_row[base_index] = -upper
            rows.append(upper_row)
            rhs.append(0.0)
            lower_row = np.zeros(n_variables)
            lower_row[variable_index] = -1.0
            lower_row[base_index] = lower
            rows.append(lower_row)
            rhs.append(0.0)


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    input_weight_bounds: list[tuple[float, float] | None]
    output_weight_bounds: list[tuple[float, float] | None]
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
            model = WeightRestrictedModel(
                prepared_run.input_weight_bounds,
                prepared_run.output_weight_bounds,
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
            description="权重约束 CCR（Assurance Region）；当前权重界在配置文件顶部设置",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python weight_restricted_dea.py --demo\n"
                "  python weight_restricted_dea.py data.xlsx\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        input_bounds = [
            None if bound is None else (float(bound[0]), float(bound[1]))
            for bound in INPUT_WEIGHT_BOUNDS
        ]
        output_bounds = [
            None if bound is None else (float(bound[0]), float(bound[1]))
            for bound in OUTPUT_WEIGHT_BOUNDS
        ]
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            input_weight_bounds=input_bounds,
            output_weight_bounds=output_bounds,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
