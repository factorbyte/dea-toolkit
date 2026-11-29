#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""窗口分析（Window Analysis）DEA 脚本。

方法：
  1. 按时间顺序滑动宽度为 w 的窗口；
  2. 每个窗口内把所有实体-期别观测作为 DMU，计算投入导向径向 DEA；
  3. 同一观测在多个窗口中的得分取平均，得到窗口分析效率。

模型（投入导向径向，CRS/VRS）：
    min θ
    s.t. X_ref·λ ≤ θ·x_o
         Y_ref·λ ≥ y_o
         λ ≥ 0（VRS 加 Σλ = 1）
非期望产出按投入方向并入投入块（越少越好）。

结构：
  - 顶部【用户配置区】：数据路径、窗口宽度与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - WindowAnalysisModel   窗口内径向 DEA；
  - WindowAnalysisResult  结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python window_analysis.py                    # 使用文件顶部配置区
  python window_analysis.py --demo             # 内置 4 城市 × 3 年示例
  python window_analysis.py 数据.xlsx --window 3 --returns-to-scale vrs
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
PERIOD_COLUMN = "年份"
ENTITY_COLUMNS = ["城市代码"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

WINDOW_WIDTH = 3             # 窗口宽度（期数）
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
        period_column=PERIOD_COLUMN,
        entity_columns=tuple(ENTITY_COLUMNS),
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class WindowAnalysisResult:
    """窗口分析结果。"""

    dmu_names: list[str]
    entities: list[str]
    periods: list[str]
    average_scores: np.ndarray
    window_counts: np.ndarray
    ranks: np.ndarray
    efficiency_mask: np.ndarray
    returns_to_scale: str
    window_width: int
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个观测展开成一条 CSV 记录。"""
        records = []
        for index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "entity": self.entities[index],
                "period": self.periods[index],
                "average_score": round_score(self.average_scores[index]),
                "window_count": int(self.window_counts[index]),
                "efficient": int(self.efficiency_mask[index]),
                "rank": int(self.ranks[index]),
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
            f"模型: 窗口分析 Window Analysis | 宽度 {self.window_width} | "
            f"{returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{'、'.join(column_names.undesirable_output_columns) or '无'}]"
        )
        report_lines.append(f"观测数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for index, dmu_name in enumerate(self.dmu_names):
            table_rows.append([
                dmu_name,
                self.entities[index],
                self.periods[index],
                f"{round_score(self.average_scores[index]):.{SCORE_DECIMALS}f}",
                str(int(self.window_counts[index])),
                str(int(self.ranks[index])),
            ])
        report_lines.append(format_table(
            ["DMU", "实体", "期别", "平均得分", "窗口数", "排名"], table_rows
        ))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"窗口平均有效观测共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 得分为观测在包含它的所有窗口中的投入导向效率均值；"
            "窗口数表示参与平均的窗口数量"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class WindowAnalysisModel:
    """窗口分析求解器（投入导向径向）。

    参数:
        window_width: 窗口宽度（期数，≥2）
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定有效性的容差
    """

    def __init__(self, window_width: int = 3, returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if not isinstance(window_width, int) or window_width < 2:
            raise ValueError("window_width 必须为不小于 2 的整数")
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.window_width = window_width
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> WindowAnalysisResult:
        """对面板执行窗口分析。

        处理逻辑：按时间排序期别 → 滑动窗口 → 每个窗口内求所有观测的投入导向
        径向效率 → 对每个观测跨窗口取平均。

        参数:
            data: 含期别/实体元数据的面板 DEAData。

        返回:
            WindowAnalysisResult。

        副作用:
            无；每个窗口内的每个观测求解一个线性规划。
        """
        periods = sorted(set(data.periods))
        if not periods or any(not period for period in periods):
            raise ValueError("窗口分析需要非空的期别列")
        if any(not entity for entity in data.entities):
            raise ValueError("窗口分析需要非空的实体列")
        if len(periods) < self.window_width:
            raise ValueError(
                f"期别数 {len(periods)} 小于窗口宽度 {self.window_width}"
            )

        n_undesirable = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable else data.input_matrix
        )
        outputs = data.desirable_output_matrix
        period_array = np.asarray(data.periods)
        windows = [
            periods[start:start + self.window_width]
            for start in range(len(periods) - self.window_width + 1)
        ]
        score_sums = np.zeros(len(data.dmu_names))
        score_counts = np.zeros(len(data.dmu_names), dtype=int)
        for window in windows:
            reference_indices = np.flatnonzero(np.isin(period_array, window))
            for dmu_index in reference_indices:
                score_sums[dmu_index] += self._solve_radial(
                    model_inputs, outputs, reference_indices, int(dmu_index)
                )
                score_counts[dmu_index] += 1

        average_scores = np.divide(
            score_sums, score_counts,
            out=np.full_like(score_sums, np.nan), where=score_counts > 0,
        )
        if np.any(np.isnan(average_scores)):
            raise RuntimeError("部分观测不属于任何窗口，无法计算平均效率")
        efficiency_mask = np.asarray(
            average_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return WindowAnalysisResult(
            dmu_names=data.dmu_names,
            entities=list(data.entities),
            periods=list(data.periods),
            average_scores=average_scores,
            window_counts=score_counts,
            ranks=assign_ranks_with_ties(average_scores),
            efficiency_mask=efficiency_mask,
            returns_to_scale=self.returns_to_scale,
            window_width=self.window_width,
            notes=[],
        )

    def _solve_radial(self, model_inputs: np.ndarray, outputs: np.ndarray,
                      reference_indices: np.ndarray, dmu_index: int) -> float:
        """求解指定参考集下的投入导向径向效率。

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）。
            outputs: (s, n) 期望产出。
            reference_indices: 参考集 DMU 列下标。
            dmu_index: 被评价观测的列下标。
        返回:
            投入效率 θ。
        副作用:
            无；求解一个线性规划。
        """
        reference_inputs = model_inputs[:, reference_indices]
        reference_outputs = outputs[:, reference_indices]
        n_inputs = model_inputs.shape[0]
        n_outputs = outputs.shape[0]
        n_reference_dmus = reference_indices.size
        n_variables = n_reference_dmus + 1
        theta_column = n_reference_dmus
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = outputs[:, dmu_index]

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[theta_column] = 1.0
        inequality_matrix = np.zeros((n_inputs + n_outputs, n_variables))
        inequality_rhs = np.zeros(n_inputs + n_outputs)
        inequality_matrix[:n_inputs, :n_reference_dmus] = reference_inputs
        inequality_matrix[:n_inputs, theta_column] = -dmu_inputs
        inequality_matrix[n_inputs:, :n_reference_dmus] = -reference_outputs
        inequality_rhs[n_inputs:] = -dmu_outputs

        equality_matrix = None
        equality_rhs = None
        if self.returns_to_scale == "vrs":
            equality_matrix = np.zeros((1, n_variables))
            equality_matrix[0, :n_reference_dmus] = 1.0
            equality_rhs = np.array([1.0])

        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"窗口分析径向求解失败（第 {dmu_index + 1} 个观测）",
        )
        return float(solution.x[theta_column])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    window_width: int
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
            model = WindowAnalysisModel(
                window_width=prepared_run.window_width,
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
            description="窗口分析 Window Analysis（投入导向径向）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python window_analysis.py --demo\n"
                "  python window_analysis.py --demo --window 2 --returns-to-scale vrs\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--window", type=int, default=None,
                                     help="窗口宽度（期数）；缺省用 WINDOW_WIDTH")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        window_width = (
            arguments.window if arguments.window is not None else WINDOW_WIDTH
        )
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
            window_width=window_width,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
