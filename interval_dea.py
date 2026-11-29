#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""区间/模糊 DEA：投入产出的不确定性边界。

模型：
  数据按相对不确定度 p 构造区间：
      x ∈ [x(1-p), x(1+p)],  y ∈ [y(1-p), y(1+p)]
  对每个 DMU 计算投入导向径向效率的下界与上界：
  - 下界（最差情形）：自身投入取上界、产出取下界；其他 DMU 投入取下界、
    产出取上界；
  - 上界（最好情形）：自身投入取下界、产出取上界；其他 DMU 投入取上界、
    产出取下界；
  - 中心得分：原始数据下的径向效率。
  `MODE="fuzzy"` 使用三角模糊数的 α=0 支撑区间（上/下界）和 α=1 中心，
  采用对称相对扩散 p。

非期望产出按投入方向并入投入块（越少越好），并随投入区间变化。

结构：
  - 顶部【用户配置区】：数据路径、区间/模糊模式与不确定度；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - IntervalDEAModel  下界/上界/中心效率；
  - IntervalDEAResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python interval_dea.py                    # 使用文件顶部配置区
  python interval_dea.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

MODE = "interval"            # "interval" 或 "fuzzy"
UNCERTAINTY_PERCENT = 0.05   # 相对扩散比例，例如 0.05 = ±5%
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
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class IntervalDEAResult:
    """区间/模糊 DEA 结果。"""

    dmu_names: list[str]
    lower_scores: np.ndarray
    upper_scores: np.ndarray
    center_scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    mode: str
    uncertainty_percent: float
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for index, dmu_name in enumerate(self.dmu_names):
            lower = self.lower_scores[index]
            upper = self.upper_scores[index]
            midpoint = 0.5 * (lower + upper)
            records.append({
                "dmu": dmu_name,
                "lower_score": None if np.isnan(lower) else round_score(lower),
                "upper_score": None if np.isnan(upper) else round_score(upper),
                "center_score": round_score(self.center_scores[index]),
                "midpoint_score": None if np.isnan(midpoint) else round_score(midpoint),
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
        mode_description = "三角模糊（α=0 支撑/α=1 中心）" if self.mode == "fuzzy" else "区间"
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        report_lines = [
            f"模型: {mode_description} DEA | {returns_to_scale_description} | "
            f"不确定度 ±{self.uncertainty_percent:.2%}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"投入: {'、'.join(column_names.input_columns)} | "
            f"期望产出: {'、'.join(column_names.desirable_output_columns)} | "
            f"非期望产出: {'、'.join(column_names.undesirable_output_columns) or '无'}"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for index, dmu_name in enumerate(self.dmu_names):
            lower = self.lower_scores[index]
            upper = self.upper_scores[index]
            table_rows.append([
                dmu_name,
                "-" if np.isnan(lower)
                else f"{round_score(lower):.{SCORE_DECIMALS}f}",
                "-" if np.isnan(upper)
                else f"{round_score(upper):.{SCORE_DECIMALS}f}",
                f"{round_score(self.center_scores[index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[index])),
            ])
        report_lines.append(format_table(
            ["DMU", "下界", "上界", "中心", "排名"], table_rows
        ))
        report_lines.append("")
        report_lines.append(
            "说明: 下界/上界为自身与参考集在区间端点的最差/最好径向效率；"
            "排名按区间中点"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class IntervalDEAModel:
    """区间/模糊 DEA 求解器（投入导向径向）。

    参数:
        mode: "interval" 或 "fuzzy"
        uncertainty_percent: 相对扩散比例
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定中心有效的容差
    """

    def __init__(self, mode: str = "interval",
                 uncertainty_percent: float = 0.05,
                 returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        mode = mode.lower()
        returns_to_scale = returns_to_scale.lower()
        if mode not in ("interval", "fuzzy"):
            raise ValueError("mode 只能取 'interval' 或 'fuzzy'")
        if not 0 <= uncertainty_percent < 1:
            raise ValueError("uncertainty_percent 必须在 [0, 1) 内")
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        self.mode = mode
        self.uncertainty_percent = float(uncertainty_percent)
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> IntervalDEAResult:
        """计算中心、下界与上界效率。"""
        n_undesirable = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable else data.input_matrix
        )
        outputs = data.desirable_output_matrix
        spread = self.uncertainty_percent
        n_dmus = model_inputs.shape[1]
        center_scores = np.empty(n_dmus)
        lower_scores = np.empty(n_dmus)
        upper_scores = np.empty(n_dmus)
        notes: list[str] = []
        for dmu_index in range(n_dmus):
            center = self._solve_radial(
                model_inputs, outputs, model_inputs, outputs, dmu_index
            )
            if center is None:
                raise RuntimeError(
                    f"区间 DEA 中心效率求解失败（第 {dmu_index + 1} 个 DMU）"
                )
            center_scores[dmu_index] = center
            # 下界：自身投入取上界、产出取下界，其他 DMU 取相反端点
            lower = self._solve_radial(
                model_inputs * (1.0 + spread), outputs * (1.0 - spread),
                model_inputs * (1.0 - spread), outputs * (1.0 + spread),
                dmu_index,
            )
            # 上界：自身投入取下界、产出取上界，其他 DMU 取相反端点
            upper = self._solve_radial(
                model_inputs * (1.0 - spread), outputs * (1.0 + spread),
                model_inputs * (1.0 + spread), outputs * (1.0 - spread),
                dmu_index,
            )
            if lower is None or upper is None:
                notes.append(
                    f"DMU '{data.dmu_names[dmu_index]}' 的区间端点 LP 不可行，区间留空"
                )
                lower_scores[dmu_index] = np.nan
                upper_scores[dmu_index] = np.nan
                continue
            if lower > upper:
                lower, upper = upper, lower
            lower_scores[dmu_index] = lower
            upper_scores[dmu_index] = upper
        efficiency_mask = np.asarray(
            center_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        midpoints = 0.5 * (lower_scores + upper_scores)
        rank_basis = np.where(np.isnan(midpoints), center_scores, midpoints)
        return IntervalDEAResult(
            dmu_names=data.dmu_names,
            lower_scores=lower_scores,
            upper_scores=upper_scores,
            center_scores=center_scores,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(rank_basis),
            mode=self.mode,
            uncertainty_percent=spread,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _solve_radial(self, own_inputs: np.ndarray, own_outputs: np.ndarray,
                      peer_inputs: np.ndarray, peer_outputs: np.ndarray,
                      dmu_index: int) -> float | None:
        """在给定端点数据下求解投入导向径向效率。

        参数:
            own_inputs: 被评价 DMU 的投入端点数据。
            own_outputs: 被评价 DMU 的产出端点数据。
            peer_inputs: 参考集所有 DMU 的投入端点数据。
            peer_outputs: 参考集所有 DMU 的产出端点数据。
            dmu_index: 被评价 DMU 下标。
        返回:
            θ；端点 LP 不可行时返回 None。
        副作用:
            无；求解一个线性规划。
        """
        n_inputs, n_dmus = peer_inputs.shape
        n_outputs = peer_outputs.shape[0]
        n_variables = n_dmus + 1
        theta_column = n_dmus
        objective = np.zeros(n_variables)
        objective[theta_column] = 1.0
        inequality = np.zeros((n_inputs + n_outputs, n_variables))
        inequality[:n_inputs, :n_dmus] = peer_inputs
        inequality[:n_inputs, theta_column] = -own_inputs[:, dmu_index]
        inequality[n_inputs:, :n_dmus] = -peer_outputs
        rhs = np.zeros(n_inputs + n_outputs)
        rhs[n_inputs:] = -own_outputs[:, dmu_index]
        equality_matrix, equality_rhs = self._convexity(n_variables, n_dmus)
        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality, inequality_rhs=rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"区间 DEA 求解失败（第 {dmu_index + 1} 个 DMU）",
            require_success=False,
        )
        if not solution.success:
            return None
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
    mode: str
    uncertainty_percent: float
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
            model = IntervalDEAModel(
                mode=prepared_run.mode,
                uncertainty_percent=prepared_run.uncertainty_percent,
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
            description="区间/模糊 DEA：投入产出的相对不确定度边界；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python interval_dea.py --demo --uncertainty 0.05\n"
                "  python interval_dea.py --demo --mode fuzzy --uncertainty 0.1\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--mode", choices=("interval", "fuzzy"), default=None,
                                     help="模式: interval 或 fuzzy；缺省用 MODE")
        argument_parser.add_argument("--uncertainty", type=float, default=None,
                                     help="相对不确定度；缺省用 UNCERTAINTY_PERCENT")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        mode = arguments.mode if arguments.mode is not None else MODE
        uncertainty_percent = (
            arguments.uncertainty if arguments.uncertainty is not None
            else UNCERTAINTY_PERCENT
        )
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            mode=mode,
            uncertainty_percent=uncertainty_percent,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=EFFICIENCY_TOLERANCE,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
