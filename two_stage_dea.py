#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""串行两阶段网络 DEA（Kao–Hwang 合作式乘数模型）。

结构：阶段 1 用投入 X 生产中间产品 Z；阶段 2 用 Z 生产最终产出 Y。

合作式（centralized）乘数模型：
    max  Σ_r u_r·Y_ro
    s.t. Σ_i v_i·X_io = 1
         Σ_c w_c·Z_cj - Σ_i v_i·X_ij ≤ 0   （阶段 1，所有 j）
         Σ_r u_r·Y_rj - Σ_c w_c·Z_cj ≤ 0   （阶段 2，所有 j）
         u, v, w ≥ 0
整体效率 E = u·Y_o；阶段效率 e1 = w·Z_o/(v·X_o)，
e2 = u·Y_o/(w·Z_o)，且 E = e1·e2。
在整体效率固定后，第二阶段 LP 最大化 e1 以给出阶段效率分解；
这是 Kao–Hwang 处理乘数非唯一性的常用方式。

当前为 CRS 串行模型，不包含共享投入和阶段 2 的额外投入。

结构：
  - 顶部【用户配置区】：数据路径、中间产品与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - TwoStageModel    整体与阶段效率求解；
  - TwoStageResult   结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python two_stage_dea.py                    # 使用文件顶部配置区
  python two_stage_dea.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
INTERMEDIATE_COLUMNS = ["工业增加值"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = []          # 两阶段模型暂不处理当前期非期望产出

RESULT_FILE = None                       # 结果 CSV 输出路径；None 表示不导出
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
        intermediate_columns=tuple(INTERMEDIATE_COLUMNS),
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class TwoStageResult:
    """两阶段网络 DEA 结果。"""

    dmu_names: list[str]
    overall_scores: np.ndarray
    stage1_scores: np.ndarray
    stage2_scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "overall_score": round_score(self.overall_scores[dmu_index]),
                "stage1_score": round_score(self.stage1_scores[dmu_index]),
                "stage2_score": round_score(self.stage2_scores[dmu_index]),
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
        report_lines = ["模型: 串行两阶段网络 DEA（Kao–Hwang 合作式） | CRS"]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"阶段 1 投入: {'、'.join(column_names.input_columns)} → "
            f"中间产品: {'、'.join(column_names.intermediate_columns)} → "
            f"阶段 2 产出: {'、'.join(column_names.desirable_output_columns)}"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            table_rows.append([
                dmu_name,
                f"{round_score(self.overall_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.stage1_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.stage2_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(
            ["DMU", "综合得分", "阶段1", "阶段2", "排名"], table_rows
        ))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"综合有效 DMU 共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 整体效率 = 阶段1效率 × 阶段2效率；阶段效率在整体效率固定后"
            "最大化阶段1得到，乘数非唯一时分解可能不唯一"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class TwoStageModel:
    """串行两阶段网络 DEA 求解器（Kao–Hwang 合作式，CRS）。

    参数:
        efficiency_tolerance: 判定整体有效性的容差
    """

    def __init__(self, efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> TwoStageResult:
        """求解所有 DMU 的整体效率与阶段效率。

        处理逻辑：先求合作式整体乘数模型 → 固定整体效率后最大化阶段 1 效率 →
        由 E=e1·e2 得到阶段 2 效率。

        参数:
            data: 含中间产品矩阵的 DEAData。

        返回:
            TwoStageResult。

        副作用:
            无；每个 DMU 求解 2 个线性规划。
        """
        if data.intermediate_matrix.shape[0] == 0:
            raise ValueError("两阶段网络 DEA 至少需要 1 个中间产品列")
        X = data.input_matrix
        Z = data.intermediate_matrix
        Y = data.desirable_output_matrix
        n_dmus = X.shape[1]
        overall_scores = np.empty(n_dmus)
        stage1_scores = np.empty(n_dmus)
        stage2_scores = np.empty(n_dmus)
        notes: list[str] = []
        if data.undesirable_output_matrix.shape[0]:
            notes.append(
                "两阶段网络模型暂未纳入非期望产出；当前期非期望产出已被忽略"
            )
        for dmu_index in range(n_dmus):
            overall, e1, e2 = self._solve_dmu(X, Z, Y, dmu_index)
            overall_scores[dmu_index] = overall
            stage1_scores[dmu_index] = e1
            stage2_scores[dmu_index] = e2
        efficiency_mask = np.asarray(
            overall_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return TwoStageResult(
            dmu_names=data.dmu_names,
            overall_scores=overall_scores,
            stage1_scores=stage1_scores,
            stage2_scores=stage2_scores,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(overall_scores),
            notes=notes,
        )

    def _solve_dmu(self, X: np.ndarray, Z: np.ndarray, Y: np.ndarray,
                   dmu_index: int) -> tuple[float, float, float]:
        """求解单个 DMU 的整体与阶段效率。"""
        n_inputs = X.shape[0]
        n_intermediates = Z.shape[0]
        n_outputs = Y.shape[0]
        n_dmus = X.shape[1]
        n_variables = n_inputs + n_intermediates + n_outputs
        v_slice = slice(0, n_inputs)
        w_slice = slice(n_inputs, n_inputs + n_intermediates)
        u_slice = slice(n_inputs + n_intermediates, n_variables)

        equality_matrix = np.zeros((1, n_variables))
        equality_matrix[0, v_slice] = X[:, dmu_index]
        equality_rhs = np.array([1.0])

        inequality_matrix = np.zeros((2 * n_dmus, n_variables))
        inequality_rhs = np.zeros(2 * n_dmus)
        inequality_matrix[:n_dmus, v_slice] = -X.T
        inequality_matrix[:n_dmus, w_slice] = Z.T
        inequality_matrix[n_dmus:, w_slice] = -Z.T
        inequality_matrix[n_dmus:, u_slice] = Y.T

        objective = np.zeros(n_variables)
        objective[u_slice] = -Y[:, dmu_index]
        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"两阶段整体效率求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        overall = -float(solution.fun)
        if overall <= 0:
            raise RuntimeError(
                f"两阶段整体效率非正（第 {dmu_index + 1} 个 DMU）"
            )

        equality_matrix_2 = np.zeros((2, n_variables))
        equality_matrix_2[0, v_slice] = X[:, dmu_index]
        equality_matrix_2[1, u_slice] = Y[:, dmu_index]
        equality_rhs_2 = np.array([1.0, overall])

        objective_2 = np.zeros(n_variables)
        objective_2[w_slice] = -Z[:, dmu_index]
        solution_2 = solve_linear_program(
            objective_2,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix_2, equality_rhs=equality_rhs_2,
            error_context=f"两阶段阶段效率求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        stage1 = -float(solution_2.fun)
        if stage1 <= 0:
            raise RuntimeError(f"两阶段阶段 1 效率非正（第 {dmu_index + 1} 个 DMU）")
        stage2 = overall / stage1
        return overall, stage1, stage2


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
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
            model = TwoStageModel(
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
            description="串行两阶段网络 DEA（Kao–Hwang 合作式，CRS）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python two_stage_dea.py --demo\n"
                "  python two_stage_dea.py data.xlsx --intermediate-columns 工业增加值\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定整体有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
