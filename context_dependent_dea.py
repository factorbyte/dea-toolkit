#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context-dependent DEA 脚本（Seiford & Zhu 2003）。

方法：
  1. 分层：对其余 DMU 反复运行输出导向径向 DEA，得到第 1 层、第 2 层……
     效率前沿；每层由输出扩张得分 φ = 1 的 DMU 组成。
  2. 吸引力（Attractiveness）：DMU 相对更差层（层级 l+d）的输出导向得分 φ：
        A = 1 / φ
  3. 进步（Progress）：DMU 相对更好层（层级 l-d）的输出导向得分 φ：
        P = φ
     A、P 越大表示与比较层的距离越远；边界层或不可行时留空。

  - 输出导向径向模型（CRS 为 Seiford-Zhu 原始设定，也可选 VRS）：
        max φ
        s.t. X_ref·λ ≤ x_o,  Y_ref·λ ≥ φ·y_o,  λ ≥ 0（VRS 加 Σλ = 1）
  - 非期望产出按“投入方向”并入投入块（越少越好）。

结构：
  - 顶部【用户配置区】：数据路径、比较距离与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - ContextDependentModel  分层与 A/P 求解；
  - ContextDependentResult 结果、控制台报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python context_dependent_dea.py              # 使用文件顶部配置区
  python context_dependent_dea.py --demo       # 内置 4 城市 × 3 年示例
  python context_dependent_dea.py 数据.xlsx --distance 2 --returns-to-scale vrs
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
COMPARISON_DISTANCE = 1      # A/P 比较的层间距 d（1=相邻层）
RETURNS_TO_SCALE = "crs"     # "crs"=规模报酬不变（Seiford-Zhu 原始设定），"vrs"=可变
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
class ContextDependentResult:
    """一次 Context-dependent DEA 求解的结果。"""

    dmu_names: list[str]
    layers: np.ndarray                       # 1 开始的层级编号
    attractiveness: np.ndarray               # A（无对应层或不可行为 NaN）
    progress: np.ndarray                     # P（无对应层或不可行为 NaN）
    layer_members: list[list[str]]           # 每层的 DMU 名称
    comparison_distance: int
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            attractiveness = self.attractiveness[dmu_index]
            progress = self.progress[dmu_index]
            records.append({
                "dmu": dmu_name,
                "layer": int(self.layers[dmu_index]),
                "attractiveness": (
                    None if np.isnan(attractiveness) else round_score(attractiveness)
                ),
                "progress": None if np.isnan(progress) else round_score(progress),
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
            "模型: Context-dependent DEA（Seiford & Zhu 2003） | 输出导向 | "
            f"{returns_to_scale_description} | 比较距离 d={self.comparison_distance}"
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

        table_header = ["DMU", "层级", "吸引力 A", "进步 P"]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            attractiveness = self.attractiveness[dmu_index]
            progress = self.progress[dmu_index]
            table_rows.append([
                dmu_name,
                str(int(self.layers[dmu_index])),
                "-" if np.isnan(attractiveness)
                else f"{round_score(attractiveness):.{SCORE_DECIMALS}f}",
                "-" if np.isnan(progress)
                else f"{round_score(progress):.{SCORE_DECIMALS}f}",
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        for layer_index, member_names in enumerate(self.layer_members, start=1):
            layer_tag = "（最优）" if layer_index == 1 else ""
            report_lines.append(
                f"第 {layer_index} 层{layer_tag}共 {len(member_names)} 个: "
                f"{'、'.join(member_names)}"
            )
        report_lines.append("")
        report_lines.append(
            "说明: 吸引力 A 相对更差层（l+d），进步 P 相对更好层（l-d）；"
            "数值越大表示与比较层距离越远"
        )
        report_lines.append("说明: 边界层没有对应比较层，或线性规划不可行时 A/P 留空")
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


@dataclass(frozen=True)
class OutputRadialContext:
    """输出导向径向 DEA 的参考集上下文。"""

    model_inputs: np.ndarray
    desirable_outputs: np.ndarray
    reference_indices: np.ndarray


class ContextDependentModel:
    """Context-dependent DEA 求解器（输出导向分层 + 吸引力/进步）。

    参数:
        comparison_distance: A/P 比较的层间距 d（≥1）
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定 φ = 1 的容差
    """

    def __init__(self, comparison_distance: int = 1,
                 returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if not isinstance(comparison_distance, int) or comparison_distance < 1:
            raise ValueError("comparison_distance 必须为不小于 1 的整数")
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.comparison_distance = comparison_distance
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> ContextDependentResult:
        """分层并计算每个 DMU 的吸引力与进步。

        处理逻辑：输出导向径向 DEA 逐层识别并剔除有效单元 → 为每个 DMU
        记录层级 → 分别相对 l+d 与 l-d 层求解 A/P。

        参数:
            data: 已完成 IO 校验的 DEAData。

        返回:
            ContextDependentResult，包含层级、A/P、各层成员与提示。

        副作用:
            无；会为分层和每个 A/P 比较求解若干线性规划。
        """
        n_dmus = data.input_matrix.shape[1]
        if n_dmus < 2:
            raise ValueError("Context-dependent DEA 至少需要 2 个 DMU")
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable_outputs else data.input_matrix
        )
        desirable_outputs = data.desirable_output_matrix

        layer_indices = self._stratify(model_inputs, desirable_outputs)
        layers = np.empty(n_dmus, dtype=int)
        layer_members = [
            [data.dmu_names[dmu_index] for dmu_index in layer]
            for layer in layer_indices
        ]
        for layer_index, member_indices in enumerate(layer_indices, start=1):
            layers[member_indices] = layer_index

        attractiveness = np.full(n_dmus, np.nan)
        progress = np.full(n_dmus, np.nan)
        notes: list[str] = []
        n_layers = len(layer_indices)
        for layer_index, member_indices in enumerate(layer_indices):
            worse_layer_index = layer_index + self.comparison_distance
            better_layer_index = layer_index - self.comparison_distance
            if worse_layer_index < n_layers:
                context = OutputRadialContext(
                    model_inputs, desirable_outputs,
                    np.asarray(layer_indices[worse_layer_index]),
                )
                for dmu_index in member_indices:
                    phi = self._solve_output_radial(
                        context, dmu_index, require_success=False
                    )
                    if phi is None:
                        notes.append(
                            f"DMU '{data.dmu_names[dmu_index]}' 的吸引力求解不可行"
                        )
                    elif phi <= MIN_SCALING_FACTOR:
                        notes.append(
                            f"DMU '{data.dmu_names[dmu_index]}' 的吸引力比较层得分为 0"
                        )
                    else:
                        attractiveness[dmu_index] = 1.0 / phi
            if better_layer_index >= 0:
                context = OutputRadialContext(
                    model_inputs, desirable_outputs,
                    np.asarray(layer_indices[better_layer_index]),
                )
                for dmu_index in member_indices:
                    phi = self._solve_output_radial(
                        context, dmu_index, require_success=False
                    )
                    if phi is None:
                        notes.append(
                            f"DMU '{data.dmu_names[dmu_index]}' 的进步求解不可行"
                        )
                    else:
                        progress[dmu_index] = phi

        if n_layers < self.comparison_distance + 1:
            notes.append(
                f"层数（{n_layers}）不足以比较距离 d={self.comparison_distance}，"
                "部分 A/P 留空"
            )

        return ContextDependentResult(
            dmu_names=data.dmu_names,
            layers=layers,
            attractiveness=attractiveness,
            progress=progress,
            layer_members=layer_members,
            comparison_distance=self.comparison_distance,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _stratify(self, model_inputs: np.ndarray,
                  desirable_outputs: np.ndarray) -> list[list[int]]:
        """反复剔除输出导向有效单元，得到各层前沿。

        处理逻辑：以剩余 DMU 为参考集计算每个 DMU 的输出导向得分 →
        φ ≈ 1 的 DMU 组成当前层 → 从剩余集合剔除后重复。

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）。
            desirable_outputs: (s, n) 期望产出。

        返回:
            从最优层到最差层的 DMU 列下标列表。

        副作用:
            无；每轮对剩余 DMU 求解线性规划。
        """
        remaining_indices = list(range(model_inputs.shape[1]))
        layer_indices: list[list[int]] = []
        while remaining_indices:
            context = OutputRadialContext(
                model_inputs, desirable_outputs, np.asarray(remaining_indices)
            )
            scores = {
                dmu_index: self._solve_output_radial(context, dmu_index)
                for dmu_index in remaining_indices
            }
            frontier = [
                dmu_index for dmu_index in remaining_indices
                if scores[dmu_index] <= 1.0 + self.efficiency_tolerance
            ]
            if not frontier:
                raise RuntimeError("分层失败：剩余 DMU 中没有输出导向有效单元")
            layer_indices.append(frontier)
            frontier_set = set(frontier)
            remaining_indices = [
                dmu_index for dmu_index in remaining_indices
                if dmu_index not in frontier_set
            ]
        return layer_indices

    def _solve_output_radial(self, context: OutputRadialContext,
                             dmu_index: int,
                             require_success: bool = True) -> float | None:
        """求解输出导向径向 DEA：参考集为 context.reference_indices 中的 DMU。

            max φ
            s.t. X_ref·λ ≤ x_o,  Y_ref·λ ≥ φ·y_o,  λ ≥ 0（VRS 加 Σλ = 1）

        参数:
            context: 参考集上下文（输入块、期望产出、参考 DMU 下标）。
            dmu_index: 被评价 DMU 的列下标。
            require_success: True 时求解失败由 solve_linear_program 抛错；
                False 时失败返回 None。

        返回:
            φ；require_success=False 且不可行时返回 None。

        副作用:
            无；仅调用线性规划求解器。
        """
        reference_inputs = context.model_inputs[:, context.reference_indices]
        reference_outputs = context.desirable_outputs[:, context.reference_indices]
        n_model_inputs = context.model_inputs.shape[0]
        n_desirable_outputs = context.desirable_outputs.shape[0]
        n_reference_dmus = context.reference_indices.size
        n_variables = n_reference_dmus + 1
        phi_column = n_reference_dmus

        dmu_inputs = context.model_inputs[:, dmu_index]
        dmu_outputs = context.desirable_outputs[:, dmu_index]

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[phi_column] = -1.0

        inequality_matrix = np.zeros((n_model_inputs + n_desirable_outputs, n_variables))
        inequality_rhs = np.zeros(n_model_inputs + n_desirable_outputs)
        inequality_matrix[:n_model_inputs, :n_reference_dmus] = reference_inputs
        inequality_rhs[:n_model_inputs] = dmu_inputs

        output_rows = slice(n_model_inputs, n_model_inputs + n_desirable_outputs)
        inequality_matrix[output_rows, :n_reference_dmus] = -reference_outputs
        inequality_matrix[output_rows, phi_column] = dmu_outputs
        inequality_rhs[output_rows] = 0.0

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
            error_context=f"输出导向径向求解失败（第 {dmu_index + 1} 个 DMU）",
            require_success=require_success,
        )
        if not solution.success:
            return None
        return float(solution.x[phi_column])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    comparison_distance: int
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
            model = ContextDependentModel(
                comparison_distance=prepared_run.comparison_distance,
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
            description="Context-dependent DEA（Seiford & Zhu 2003）分层、吸引力与进步；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python context_dependent_dea.py\n"
                "  python context_dependent_dea.py --demo --distance 2\n"
                "  python context_dependent_dea.py data.xlsx --returns-to-scale vrs\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--distance", type=int, default=None,
                                     help="A/P 比较的层间距 d（默认 COMPARISON_DISTANCE）")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定 φ = 1 的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        comparison_distance = (
            arguments.distance if arguments.distance is not None
            else COMPARISON_DISTANCE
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
            comparison_distance=comparison_distance,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
