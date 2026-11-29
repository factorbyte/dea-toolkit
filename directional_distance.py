#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方向距离函数（DDF）数据包络分析脚本。

模型（Chambers, Chung & Färe 1996）：
    max β
    s.t. Xλ + β·g_x ≤ x_o
         Yλ - β·g_y ≥ y_o
         λ ≥ 0（VRS 加 Σλ = 1）
         β ≥ 0
  - β 表示沿方向 g = (g_x, -g_y) 同时缩减投入、扩张产出的最大距离；
  - β = 0 表示 DMU 有效；β 越大越无效，排名按 β 升序；
  - 方向模式：proportional（g_x = x_o, g_y = y_o，得分具有尺度不变性）或
    unit（各指标方向为 1，要求指标单位可比）；
  - 非期望产出按“投入方向”并入投入块（越少越好），β 同时缩减非期望产出。

DDF 的 β 是距离（无效率）而非 0-1 效率得分；CSV 同时保留 β 与投影松弛。

结构：
  - 顶部【用户配置区】：数据路径、方向模式与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - DirectionalDistanceModel  DDF 求解；
  - DirectionalDistanceResult 结果、控制台报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python directional_distance.py              # 使用文件顶部配置区
  python directional_distance.py --demo       # 内置 4 城市 × 3 年示例
  python directional_distance.py 数据.xlsx --direction unit --returns-to-scale vrs
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
# 数据文件路径：支持 .csv / .xlsx / .xlsm；相对路径优先按当前工作目录，其次脚本所在目录解析
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0                                # Excel 工作表名或序号（0 开始）；CSV 忽略

# DMU 标识列：可多列，自动用 "-" 拼接为唯一名称；如 ["城市代码", "年份"] → "110000-2021"
DMU_COLUMNS = ["城市代码", "年份"]

# 指标列名：按数据表的列名填写（三组变量分开设置）
INPUT_COLUMNS = ["资本投入", "劳动投入"]                 # 投入变量
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]          # 期望产出
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]          # 非期望产出（没有就写 []）

# 模型选项
DIRECTION_MODE = "proportional"  # "proportional"=按 x_o/y_o 比例方向；"unit"=各指标方向为 1
RETURNS_TO_SCALE = "crs"         # "crs"=规模报酬不变，"vrs"=规模报酬可变
RESULT_FILE = None               # 结果 CSV 输出路径，如 "dea_results.csv"；None 表示不导出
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
class DirectionalDistanceResult:
    """一次 DDF 求解的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]
    directional_distances: np.ndarray        # β（0 表示有效）
    efficiency_mask: np.ndarray              # 是否有效（β ≈ 0）
    ranks: np.ndarray                        # 按 β 升序（并列取最小名次）
    input_slacks: np.ndarray                 # (n, m) 投入冗余（原单位）
    desirable_output_slacks: np.ndarray      # (n, s) 期望产出不足（原单位）
    undesirable_output_slacks: np.ndarray    # (n, b) 非期望产出冗余（原单位）
    direction_mode: str
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条可直接写 CSV 的记录。"""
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
        direction_description = (
            "比例方向 g=(x_o, y_o)" if self.direction_mode == "proportional"
            else "单位方向 g=1（要求指标单位可比）"
        )
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        report_lines = [
            f"模型: 方向距离函数（DDF） | {direction_description} | "
            f"{returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        undesirable_output_description = (
            "、".join(column_names.undesirable_output_columns)
            if column_names.undesirable_output_columns else "无"
        )
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{undesirable_output_description}]"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_header = ["DMU", "方向距离 β（0 为有效）", "排名"]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            table_rows.append([
                dmu_name,
                f"{round_score(self.directional_distances[dmu_index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU（β = 0）共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        report_lines.append(
            "说明: β 为沿给定方向的最大松弛距离（0 为有效），排名按 β 升序；"
            "DDF 不提供 0-1 效率得分"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        average_beta = round_score(float(np.mean(self.directional_distances)))
        report_lines.append(f"平均方向距离 β: {average_beta:.{SCORE_DECIMALS}f}")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


class DirectionalDistanceModel:
    """方向距离函数（DDF）求解器。

    参数:
        direction_mode: "proportional"（g_x = x_o, g_y = y_o）或 "unit"（g = 1）
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定 β = 0 的容差
    """

    def __init__(self, direction_mode: str = "proportional",
                 returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        direction_mode = direction_mode.lower()
        returns_to_scale = returns_to_scale.lower()
        if direction_mode not in ("proportional", "unit"):
            raise ValueError("direction_mode 只能取 'proportional' 或 'unit'")
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.direction_mode = direction_mode
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> DirectionalDistanceResult:
        """求解全部 DMU 的方向距离函数。

        处理逻辑：把非期望产出并入投入块 → 按 direction_mode 构造方向 →
        逐个 DMU 求解 max β 的 DDF 线性规划 → 汇总 β、排名与投影松弛。

        参数:
            data: 已完成 IO 校验的 DEAData。

        返回:
            DirectionalDistanceResult，包含 β、有效标记、排名与松弛。

        副作用:
            无；共求解 n 个线性规划。
        """
        n_dmus = data.input_matrix.shape[1]
        n_inputs = data.input_matrix.shape[0]
        n_desirable_outputs = data.desirable_output_matrix.shape[0]
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]

        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable_outputs else data.input_matrix
        )
        desirable_outputs = data.desirable_output_matrix

        directional_distances = np.empty(n_dmus)
        augmented_input_slacks = np.empty((n_dmus, model_inputs.shape[0]))
        desirable_output_slacks = np.empty((n_dmus, n_desirable_outputs))
        for dmu_index in range(n_dmus):
            beta, input_slacks, output_slacks = self._solve_directional_distance(
                model_inputs, desirable_outputs, dmu_index
            )
            directional_distances[dmu_index] = beta
            augmented_input_slacks[dmu_index] = input_slacks
            desirable_output_slacks[dmu_index] = output_slacks

        efficiency_mask = np.asarray(
            directional_distances <= self.efficiency_tolerance, dtype=bool
        )
        ranks = assign_ranks_with_ties(-directional_distances)
        notes: list[str] = []
        if self.direction_mode == "unit":
            notes.append("单位方向要求各指标单位可比；如需尺度不变，请使用 proportional 方向")

        return DirectionalDistanceResult(
            dmu_names=data.dmu_names,
            directional_distances=directional_distances,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            input_slacks=augmented_input_slacks[:, :n_inputs],
            desirable_output_slacks=desirable_output_slacks,
            undesirable_output_slacks=augmented_input_slacks[:, n_inputs:],
            direction_mode=self.direction_mode,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _solve_directional_distance(self, model_inputs: np.ndarray,
                                    desirable_outputs: np.ndarray,
                                    dmu_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的 DDF 线性规划。

            max β
            s.t. Xλ + β·g_x ≤ x_o
                 Yλ - β·g_y ≥ y_o
                 Σλ = 1（仅 VRS）
                 λ, β ≥ 0
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            dmu_index: 被评价 DMU 的列下标
        返回:
            (β, 输入松弛, 期望产出松弛)，松弛为投影与原值之差
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]

        if self.direction_mode == "proportional":
            direction_inputs = dmu_inputs
            direction_outputs = dmu_outputs
        else:
            direction_inputs = np.ones(n_model_inputs)
            direction_outputs = np.ones(n_desirable_outputs)

        n_variables = n_dmus + 1
        beta_column = n_dmus
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[beta_column] = -1.0

        inequality_matrix = np.zeros((n_model_inputs + n_desirable_outputs, n_variables))
        inequality_rhs = np.zeros(n_model_inputs + n_desirable_outputs)
        inequality_matrix[:n_model_inputs, :n_dmus] = model_inputs
        inequality_matrix[:n_model_inputs, beta_column] = direction_inputs
        inequality_rhs[:n_model_inputs] = dmu_inputs

        output_rows = slice(n_model_inputs, n_model_inputs + n_desirable_outputs)
        inequality_matrix[output_rows, :n_dmus] = -desirable_outputs
        inequality_matrix[output_rows, beta_column] = direction_outputs
        inequality_rhs[output_rows] = -dmu_outputs

        is_vrs = self.returns_to_scale == "vrs"
        equality_matrix = np.zeros((1 if is_vrs else 0, n_variables))
        equality_rhs = np.zeros(equality_matrix.shape[0])
        if is_vrs:
            equality_matrix[0, :n_dmus] = 1.0
            equality_rhs[0] = 1.0

        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix if is_vrs else None,
            equality_rhs=equality_rhs if is_vrs else None,
            error_context=f"DDF 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        beta = float(solution.x[beta_column])
        lambdas = solution.x[:n_dmus]
        input_slacks = dmu_inputs - model_inputs @ lambdas - beta * direction_inputs
        output_slacks = desirable_outputs @ lambdas - beta * direction_outputs - dmu_outputs
        return beta, np.maximum(input_slacks, 0.0), np.maximum(output_slacks, 0.0)


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    direction_mode: str
    returns_to_scale: str
    efficiency_tolerance: float
    result_file: str | None
    source_description: str


class CommandLineApplication:
    """命令行应用入口：解析参数（缺省回落到文件顶部配置区），执行 DEA 并输出结果。"""

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """执行一次完整流程。"""
        argument_parser = cls._create_argument_parser()
        arguments = argument_parser.parse_args(argv)
        try:
            prepared_run = cls._prepare_run(arguments)
            model = DirectionalDistanceModel(
                direction_mode=prepared_run.direction_mode,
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
            description="方向距离函数（DDF）数据包络分析；不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python directional_distance.py\n"
                "  python directional_distance.py --demo --direction proportional\n"
                "  python directional_distance.py data.xlsx --direction unit "
                "--returns-to-scale vrs --result-file 结果.csv\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--direction", choices=("proportional", "unit"),
                                     default=None,
                                     help="方向模式: proportional=按 x_o/y_o 比例, unit=各指标为 1；"
                                          "缺省用 DIRECTION_MODE")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定 β = 0 的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        direction_mode = (
            arguments.direction if arguments.direction is not None else DIRECTION_MODE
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
            direction_mode=direction_mode,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
