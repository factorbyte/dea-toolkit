#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""严格非期望产出 SBM（Tone 2003）脚本。

模型（非导向）：
    ρ = [1 - (1/m)·Σ_i s⁻_i/x_io] /
        [1 + (1/(s+b))·(Σ_r s⁺_r/y_ro + Σ_q s^b_q/b_qo)]
    s.t. Xλ + s⁻ = x_o
         Yλ - s⁺ = y_o
         Bλ + s^b = b_o
         λ ≥ 0（VRS 加 Σλ = 1）
    s⁻, s⁺, s^b ≥ 0
其中 B 为非期望产出：投影要求 Bλ ≤ b_o，s^b 为“非期望产出冗余”。
本模型把非期望产出作为越少越好的产出处理（强可处置），与
`super_sbm.py` 把非期望产出并入投入块的简化做法不同。

Charnes-Cooper 变换后：变量 Λ=tλ、S⁻=ts⁻、S⁺=ts⁺、S^b=ts^b、t。
    min t - (1/m)·Σ_i S⁻_i/x_io
    s.t. XΛ + S⁻ - t·x_o = 0
         YΛ - S⁺ - t·y_o = 0
         BΛ + S^b - t·b_o = 0
         t + (1/(s+b))·(Σ_r S⁺_r/y_ro + Σ_q S^b_q/b_qo) = 1
         ΣΛ - t = 0（仅 VRS）
         Λ, S⁻, S⁺, S^b, t ≥ 0

结构：
  - 顶部【用户配置区】：数据路径、规模报酬与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - UndesirableSBMModel   求解；
  - UndesirableSBMResult  结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python undesirable_sbm.py                    # 使用文件顶部配置区
  python undesirable_sbm.py --demo             # 内置 4 城市 × 3 年示例
  python undesirable_sbm.py 数据.xlsx --returns-to-scale vrs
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
    MIN_SCALING_FACTOR,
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
class UndesirableSBMResult:
    """严格非期望产出 SBM 的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]
    scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    input_slacks: np.ndarray
    desirable_output_slacks: np.ndarray
    undesirable_output_slacks: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        if (len(column_names.input_columns) != self.input_slacks.shape[1]
                or len(column_names.desirable_output_columns)
                != self.desirable_output_slacks.shape[1]
                or len(column_names.undesirable_output_columns)
                != self.undesirable_output_slacks.shape[1]):
            raise ValueError("指标名称数量与松弛矩阵不匹配")

        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            record: dict[str, object] = {
                "dmu": dmu_name,
                "score": round_score(self.scores[dmu_index]),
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
            f"模型: SBM-Undesirable（Tone 2003） | {returns_to_scale_description}"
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
            table_rows.append([
                dmu_name,
                f"{round_score(self.scores[dmu_index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(["DMU", "得分", "排名"], table_rows))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU（ρ = 1）共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 非期望产出作为越少越好的产出进入分母；松弛可用 --result-file 导出 CSV 查看"
        )
        report_lines.append(
            f"平均得分: {round_score(float(np.mean(self.scores))):.{SCORE_DECIMALS}f}"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class UndesirableSBMModel:
    """严格非期望产出 SBM 求解器。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定 ρ = 1 的容差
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

    def solve(self, data: DEAData) -> UndesirableSBMResult:
        """求解全部 DMU 的严格非期望产出 SBM。

        处理逻辑：逐个 DMU 用 Charnes-Cooper 变换后的 LP 求标准 SBM-Undesirable
        得分、松弛、有效标记与排名。

        参数:
            data: 已完成 IO 校验且至少含一个非期望产出的 DEAData。

        返回:
            UndesirableSBMResult。

        副作用:
            无；共求解 n 个线性规划。
        """
        n_dmus = data.input_matrix.shape[1]
        n_inputs = data.input_matrix.shape[0]
        n_desirable_outputs = data.desirable_output_matrix.shape[0]
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]
        if n_undesirable_outputs == 0:
            raise ValueError("严格非期望产出 SBM 至少需要 1 个非期望产出列")

        scores = np.empty(n_dmus)
        input_slacks = np.empty((n_dmus, n_inputs))
        desirable_output_slacks = np.empty((n_dmus, n_desirable_outputs))
        undesirable_output_slacks = np.empty((n_dmus, n_undesirable_outputs))
        for dmu_index in range(n_dmus):
            score, slacks_in, slacks_good, slacks_bad = self._solve_standard(
                data, dmu_index
            )
            scores[dmu_index] = score
            input_slacks[dmu_index] = slacks_in
            desirable_output_slacks[dmu_index] = slacks_good
            undesirable_output_slacks[dmu_index] = slacks_bad

        efficiency_mask = np.asarray(
            scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        ranks = assign_ranks_with_ties(scores)
        return UndesirableSBMResult(
            dmu_names=data.dmu_names,
            scores=scores,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            input_slacks=input_slacks,
            desirable_output_slacks=desirable_output_slacks,
            undesirable_output_slacks=undesirable_output_slacks,
            returns_to_scale=self.returns_to_scale,
            notes=[],
        )

    def _solve_standard(self, data: DEAData, dmu_index: int
                        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的 LP。

        参数:
            data: 已校验的 DEAData
            dmu_index: 被评价 DMU 的列下标
        返回:
            (得分, 投入松弛, 期望产出松弛, 非期望产出松弛)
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

        input_slack_start = n_dmus
        good_slack_start = input_slack_start + m
        bad_slack_start = good_slack_start + s
        scale_column = bad_slack_start + b
        n_variables = scale_column + 1

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[scale_column] = 1.0
        objective_coefficients[input_slack_start:input_slack_start + m] = (
            -1.0 / (m * x_o)
        )

        is_vrs = self.returns_to_scale == "vrs"
        n_constraints = m + s + b + 1 + (1 if is_vrs else 0)
        equality_matrix = np.zeros((n_constraints, n_variables))
        equality_rhs = np.zeros(n_constraints)

        equality_matrix[:m, :n_dmus] = X
        equality_matrix[np.arange(m), input_slack_start + np.arange(m)] = 1.0
        equality_matrix[:m, scale_column] = -x_o
        equality_rhs[:m] = 0.0

        good_rows = slice(m, m + s)
        equality_matrix[good_rows, :n_dmus] = Y
        equality_matrix[m + np.arange(s), good_slack_start + np.arange(s)] = -1.0
        equality_matrix[good_rows, scale_column] = -y_o
        equality_rhs[good_rows] = 0.0

        bad_rows = slice(m + s, m + s + b)
        equality_matrix[bad_rows, :n_dmus] = B
        equality_matrix[m + s + np.arange(b), bad_slack_start + np.arange(b)] = 1.0
        equality_matrix[bad_rows, scale_column] = -b_o
        equality_rhs[bad_rows] = 0.0

        normalization_row = m + s + b
        denominator_count = s + b
        equality_matrix[normalization_row,
                        good_slack_start:good_slack_start + s] = (
            1.0 / (denominator_count * y_o)
        )
        equality_matrix[normalization_row,
                        bad_slack_start:bad_slack_start + b] = (
            1.0 / (denominator_count * b_o)
        )
        equality_matrix[normalization_row, scale_column] = 1.0
        equality_rhs[normalization_row] = 1.0

        if is_vrs:
            equality_matrix[normalization_row + 1, :n_dmus] = 1.0
            equality_matrix[normalization_row + 1, scale_column] = -1.0

        solution = solve_linear_program(
            objective_coefficients,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"SBM-Undesirable 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        scaling_factor = float(solution.x[scale_column])
        if scaling_factor <= MIN_SCALING_FACTOR:
            raise RuntimeError(
                f"SBM-Undesirable 缩放因子 t 非正（第 {dmu_index + 1} 个 DMU）"
            )
        input_slacks = solution.x[input_slack_start:input_slack_start + m]
        good_slacks = solution.x[good_slack_start:good_slack_start + s]
        bad_slacks = solution.x[bad_slack_start:bad_slack_start + b]
        return (
            float(solution.fun),
            input_slacks / scaling_factor,
            good_slacks / scaling_factor,
            bad_slacks / scaling_factor,
        )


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
            model = UndesirableSBMModel(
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
            description="严格非期望产出 SBM（Tone 2003）；不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python undesirable_sbm.py\n"
                "  python undesirable_sbm.py --demo --returns-to-scale vrs\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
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
