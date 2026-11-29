#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""加性族数据包络分析脚本：Additive 与 RAM。

模型：
  1. Additive（Charnes et al. 1985）：最大化投入冗余与期望产出不足之和
         max Σ_i s⁻_i + Σ_r s⁺_r
         s.t. Xλ + s⁻ = x_o,  Yλ - s⁺ = y_o,  λ ≥ 0（VRS 加 Σλ = 1）
     目标值为 0 表示有效；模型本身不提供 0-1 效率得分，排名按目标值升序。
  2. RAM（Range-Adjusted Measure，Cooper et al. 1999）：
     以各指标极差的倒数为权重，最大化加权松弛和，并给出 RAM 得分
         Γ = 1 - [Σ_i s⁻_i/R⁻_i + Σ_r s⁺_r/R⁺_r] / (有效指标数)
     RAM 要求 VRS（规模报酬可变），得分 ∈ [0, 1]。
  3. 非期望产出按“投入方向”并入投入块（越少越好）。

结构：
  - 顶部【用户配置区】：数据路径、模型选择与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - SlackSumModel    Additive / RAM 求解；
  - SlackSumResult   结果、控制台报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python additive_models.py                 # 使用文件顶部配置区
  python additive_models.py --demo          # 内置 4 城市 × 3 年示例
  python additive_models.py 数据.xlsx --model additive --returns-to-scale crs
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
MODEL = "ram"                # "additive"=加性模型（目标值），"ram"=范围调整测度（得分）
RETURNS_TO_SCALE = "vrs"     # "crs"=规模报酬不变，"vrs"=规模报酬可变；RAM 仅支持 vrs
RESULT_FILE = None           # 结果 CSV 输出路径，如 "dea_results.csv"；None 表示不导出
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
class SlackSumResult:
    """Additive / RAM 的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]
    model_name: str                          # "additive" / "ram"
    measure_key: str                         # CSV 中的主指标列名
    measure_label: str                       # 报表中的主指标名称
    average_label: str                       # 报表中的平均值名称
    measure_values: np.ndarray               # 主指标（得分或目标值）
    secondary_key: str | None                # CSV 中的次指标列名（RAM 的目标值）
    secondary_label: str | None              # 报表中的次指标名称
    secondary_values: np.ndarray | None      # 次指标
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    input_slacks: np.ndarray                 # (n, m) 投入冗余（原单位）
    desirable_output_slacks: np.ndarray      # (n, s) 期望产出不足（原单位）
    undesirable_output_slacks: np.ndarray    # (n, b) 非期望产出冗余（原单位）
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条可直接写 CSV 的记录。

        参数:
            column_names: 三组指标列名，数量须与松弛矩阵一致
        返回:
            list[dict]，含主指标、次指标（RAM）、有效标记、排名与各指标松弛
        """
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
                "model": self.model_name,
                self.measure_key: round_score(self.measure_values[dmu_index]),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            }
            if self.secondary_key is not None and self.secondary_values is not None:
                record[self.secondary_key] = round_score(
                    self.secondary_values[dmu_index]
                )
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
        model_title = (
            "加性模型（Additive）" if self.model_name == "additive"
            else "范围调整测度（RAM）"
        )
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        report_lines = [f"模型: {model_title} | {returns_to_scale_description}"]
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

        table_header = ["DMU", self.measure_label]
        if self.secondary_label is not None:
            table_header.append(self.secondary_label)
        table_header.append("排名")
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            row = [
                dmu_name,
                f"{round_score(self.measure_values[dmu_index]):.{SCORE_DECIMALS}f}",
            ]
            if self.secondary_values is not None:
                row.append(
                    f"{round_score(self.secondary_values[dmu_index]):.{SCORE_DECIMALS}f}"
                )
            row.append(str(int(self.ranks[dmu_index])))
            table_rows.append(row)
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU 共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        if self.model_name == "additive":
            report_lines.append(
                "说明: 加性模型报告松弛和（0 为有效），目标值越小越有效；"
                "该模型不提供 0-1 效率得分"
            )
        else:
            report_lines.append(
                "说明: RAM 权重为指标极差的倒数；得分 = 1 - 加权松弛和 / 有效指标数"
            )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        average_measure = round_score(float(np.mean(self.measure_values)))
        report_lines.append(
            f"{self.average_label}: {average_measure:.{SCORE_DECIMALS}f}"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


class SlackSumModel:
    """Additive / RAM 求解器。

    参数:
        model_name: "additive" 或 "ram"
        returns_to_scale: "crs" 或 "vrs"；RAM 仅支持 "vrs"
        efficiency_tolerance: 判定有效的容差
    """

    def __init__(self, model_name: str = "ram", returns_to_scale: str = "vrs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        model_name = model_name.lower()
        returns_to_scale = returns_to_scale.lower()
        if model_name not in ("additive", "ram"):
            raise ValueError("model_name 只能取 'additive' 或 'ram'")
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if model_name == "ram" and returns_to_scale != "vrs":
            raise ValueError("RAM 需要 VRS；如需 CRS 请使用 additive 模型")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.model_name = model_name
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> SlackSumResult:
        """求解全部 DMU 的 Additive 或 RAM 模型。

        处理逻辑：把非期望产出并入投入块 → 构造 Additive 等权或 RAM 极差权重 →
        逐个 DMU 求解加权松弛和 LP → 汇总目标值/得分、排名与松弛。

        参数:
            data: 已完成 IO 校验的 DEAData。

        返回:
            SlackSumResult，包含主指标、次指标（RAM）、有效标记、排名与松弛。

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
        model_input_weights, output_weights, active_indicator_count, notes = (
            self._build_weights(model_inputs, desirable_outputs)
        )

        objectives = np.empty(n_dmus)
        augmented_input_slacks = np.empty((n_dmus, model_inputs.shape[0]))
        desirable_output_slacks = np.empty((n_dmus, n_desirable_outputs))
        for dmu_index in range(n_dmus):
            objective, input_slacks, output_slacks = self._solve_slack_sum(
                model_inputs, desirable_outputs, model_input_weights,
                output_weights, dmu_index,
            )
            objectives[dmu_index] = objective
            augmented_input_slacks[dmu_index] = input_slacks
            desirable_output_slacks[dmu_index] = output_slacks

        objectives = np.maximum(objectives, 0.0)  # 松弛和非负；清除求解器的 -0 抖动
        efficiency_mask = np.asarray(
            objectives <= self.efficiency_tolerance, dtype=bool
        )
        if self.model_name == "additive":
            measure_key, measure_label = "additive_objective", "松弛和（0 为有效）"
            average_label = "平均松弛和"
            measure_values = objectives
            secondary_key = secondary_label = secondary_values = None
            ranks = assign_ranks_with_ties(-objectives)
        else:
            measure_key, measure_label = "ram_score", "RAM 得分"
            average_label = "平均 RAM 得分"
            measure_values = 1.0 - objectives / active_indicator_count
            if np.any(measure_values < -self.efficiency_tolerance) or np.any(
                    measure_values > 1.0 + self.efficiency_tolerance):
                notes.append("RAM 得分超出 [0, 1]，已截断；请检查指标极差与数据单位")
            measure_values = np.clip(measure_values, 0.0, 1.0)
            secondary_key, secondary_label, secondary_values = (
                "ram_objective", "加权松弛和", objectives
            )
            ranks = assign_ranks_with_ties(measure_values)

        return SlackSumResult(
            dmu_names=data.dmu_names,
            model_name=self.model_name,
            measure_key=measure_key,
            measure_label=measure_label,
            average_label=average_label,
            measure_values=measure_values,
            secondary_key=secondary_key,
            secondary_label=secondary_label,
            secondary_values=secondary_values,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            input_slacks=augmented_input_slacks[:, :n_inputs],
            desirable_output_slacks=desirable_output_slacks,
            undesirable_output_slacks=augmented_input_slacks[:, n_inputs:],
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _build_weights(self, model_inputs: np.ndarray, desirable_outputs: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
        """构造指标权重、有效指标数与提示。

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
        返回:
            (输入权重, 产出权重, 有效指标数, 提示列表)
        """
        notes: list[str] = []
        if self.model_name == "additive":
            return (
                np.ones(model_inputs.shape[0]),
                np.ones(desirable_outputs.shape[0]),
                model_inputs.shape[0] + desirable_outputs.shape[0],
                notes,
            )

        input_weights, active_input = self._range_weights(model_inputs)
        output_weights, active_output = self._range_weights(desirable_outputs)
        active_indicator_count = int(np.count_nonzero(active_input)
                                      + np.count_nonzero(active_output))
        if active_indicator_count == 0:
            raise ValueError("所有指标极差均为 0，无法计算 RAM")
        if active_indicator_count < model_inputs.shape[0] + desirable_outputs.shape[0]:
            notes.append("存在极差为 0 的指标，已从 RAM 权重与有效指标数中剔除")
        return input_weights, output_weights, active_indicator_count, notes

    @staticmethod
    def _range_weights(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """按极差倒数构造 RAM 权重，极差为 0 的指标权重为 0。

        参数:
            matrix: (指标数, DMU 数) 的指标矩阵。

        返回:
            (权重, 有效掩码)；整组极差为 0 时权重全为 0，由调用方判断是否还有有效指标。

        副作用:
            无。
        """
        ranges = matrix.max(axis=1) - matrix.min(axis=1)
        active = ranges > 0
        weights = np.zeros(ranges.shape[0])
        weights[active] = 1.0 / ranges[active]
        return weights, active

    def _solve_slack_sum(self, model_inputs: np.ndarray, desirable_outputs: np.ndarray,
                         input_weights: np.ndarray, output_weights: np.ndarray,
                         dmu_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的加权松弛和线性规划。

        变量：λ (n)、s⁻ (m)、s⁺ (s)；
            max Σ_i w⁻_i·s⁻_i + Σ_r w⁺_r·s⁺_r
            s.t. Xλ + s⁻ = x_o,  Yλ - s⁺ = y_o,  Σλ = 1（仅 VRS）
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            input_weights: 输入块权重（长度 m）
            output_weights: 期望产出权重（长度 s）
            dmu_index: 被评价 DMU 的列下标
        返回:
            (加权松弛和, 输入松弛, 期望产出松弛)
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]
        n_variables = n_dmus + n_model_inputs + n_desirable_outputs

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[n_dmus:n_dmus + n_model_inputs] = -input_weights
        objective_coefficients[n_dmus + n_model_inputs:] = -output_weights

        is_vrs = self.returns_to_scale == "vrs"
        n_constraints = n_model_inputs + n_desirable_outputs + (1 if is_vrs else 0)
        equality_matrix = np.zeros((n_constraints, n_variables))
        equality_rhs = np.zeros(n_constraints)

        equality_matrix[:n_model_inputs, :n_dmus] = model_inputs
        equality_matrix[np.arange(n_model_inputs),
                        n_dmus + np.arange(n_model_inputs)] = 1.0
        equality_rhs[:n_model_inputs] = dmu_inputs

        output_rows = slice(n_model_inputs, n_model_inputs + n_desirable_outputs)
        equality_matrix[output_rows, :n_dmus] = desirable_outputs
        equality_matrix[n_model_inputs + np.arange(n_desirable_outputs),
                        n_dmus + n_model_inputs + np.arange(n_desirable_outputs)] = -1.0
        equality_rhs[output_rows] = dmu_outputs

        if is_vrs:
            equality_matrix[n_constraints - 1, :n_dmus] = 1.0
            equality_rhs[n_constraints - 1] = 1.0

        solution = solve_linear_program(
            objective_coefficients,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"{self.model_name} 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        input_slacks = solution.x[n_dmus:n_dmus + n_model_inputs]
        output_slacks = solution.x[n_dmus + n_model_inputs:]
        return float(-solution.fun), input_slacks, output_slacks


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    model_name: str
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
            model = SlackSumModel(
                model_name=prepared_run.model_name,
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
            description="加性模型（Additive）与范围调整测度（RAM）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python additive_models.py\n"
                "  python additive_models.py --demo --model additive --returns-to-scale crs\n"
                "  python additive_models.py data.xlsx --model ram --result-file 结果.csv\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--model", choices=("additive", "ram"), default=None,
                                     help="模型: additive=加性（目标值）, ram=范围调整（得分）；"
                                          "缺省用 MODEL")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        model_name = arguments.model if arguments.model is not None else MODEL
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
            model_name=model_name,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
