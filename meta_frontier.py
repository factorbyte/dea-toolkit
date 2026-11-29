#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共同前沿（Meta-frontier）DEA 脚本。

方法：
  1. 对每个分组 g，以组内 DMU 为参考集计算组前沿投入导向径向效率 θ_g；
  2. 以全部 DMU 为参考集计算共同前沿效率 θ_meta；
  3. 技术落差比 TGR = θ_meta / θ_g（输入导向效率 ≤ 1，TGR ≤ 1）。

模型（投入导向径向，CRS/VRS）：
    min θ
    s.t. X_ref·λ ≤ θ·x_o
         Y_ref·λ ≥ y_o
         λ ≥ 0（VRS 加 Σλ = 1）
非期望产出按投入方向并入投入块（越少越好）。

结构：
  - 顶部【用户配置区】：数据路径、分组列与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - MetaFrontierModel  组前沿/共同前沿求解；
  - MetaFrontierResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python meta_frontier.py                    # 使用文件顶部配置区
  python meta_frontier.py --demo             # 内置 4 城市 × 3 年示例
  python meta_frontier.py 数据.xlsx --group-column 区域 --returns-to-scale vrs
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

GROUP_COLUMN = "区域"        # 分组列（如东/中/西部）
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
        group_column=GROUP_COLUMN,
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class MetaFrontierResult:
    """共同前沿结果。"""

    dmu_names: list[str]
    groups: list[str]
    group_efficiencies: np.ndarray
    meta_efficiencies: np.ndarray
    technology_gap_ratios: np.ndarray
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
                "group": self.groups[dmu_index],
                "group_efficiency": round_score(self.group_efficiencies[dmu_index]),
                "meta_efficiency": round_score(self.meta_efficiencies[dmu_index]),
                "technology_gap_ratio": round_score(
                    self.technology_gap_ratios[dmu_index]
                ),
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
            f"模型: 共同前沿 Meta-frontier（投入导向径向） | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{'、'.join(column_names.undesirable_output_columns) or '无'}]"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            group_efficiency = round_score(self.group_efficiencies[dmu_index])
            meta_efficiency = round_score(self.meta_efficiencies[dmu_index])
            technology_gap_ratio = round_score(
                self.technology_gap_ratios[dmu_index]
            )
            table_rows.append([
                dmu_name,
                self.groups[dmu_index],
                f"{group_efficiency:.{SCORE_DECIMALS}f}",
                f"{meta_efficiency:.{SCORE_DECIMALS}f}",
                f"{technology_gap_ratio:.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(
            ["DMU", "分组", "组前沿", "共同前沿", "TGR", "排名"], table_rows
        ))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"共同前沿有效 DMU 共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: TGR = 共同前沿效率 / 组前沿效率，≤ 1；越接近 1 说明组前沿越接近共同前沿"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class MetaFrontierModel:
    """共同前沿求解器（投入导向径向）。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定效率为 1 的容差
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

    def solve(self, data: DEAData) -> MetaFrontierResult:
        """计算组前沿、共同前沿与技术落差比。

        处理逻辑：对每个 DMU 分别以本组 DMU 与全部 DMU 为参考集求投入导向
        径向效率 → 计算 TGR = 共同前沿效率 / 组前沿效率 → 排名。

        参数:
            data: 已完成 IO 校验且每个 DMU 都有非空分组的 DEAData。

        返回:
            MetaFrontierResult。

        副作用:
            无；每个 DMU 求解 2 个线性规划。
        """
        if any(not group for group in data.groups):
            raise ValueError("共同前沿需要每个 DMU 都有非空分组（GROUP_COLUMN）")
        n_undesirable = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable else data.input_matrix
        )
        outputs = data.desirable_output_matrix
        group_labels = np.asarray(data.groups)
        all_indices = np.arange(data.input_matrix.shape[1])

        meta_efficiencies = np.empty(data.input_matrix.shape[1])
        group_efficiencies = np.empty(data.input_matrix.shape[1])
        for dmu_index in all_indices:
            meta_efficiencies[dmu_index] = self._solve_radial(
                model_inputs, outputs, all_indices, int(dmu_index)
            )
            group_indices = np.flatnonzero(group_labels == group_labels[dmu_index])
            group_efficiencies[dmu_index] = self._solve_radial(
                model_inputs, outputs, group_indices, int(dmu_index)
            )

        technology_gap_ratios = np.divide(
            meta_efficiencies, group_efficiencies,
            out=np.full_like(meta_efficiencies, np.nan), where=group_efficiencies > 0,
        )
        notes: list[str] = []
        if np.any(technology_gap_ratios > 1.0 + self.efficiency_tolerance):
            notes.append("部分 TGR 大于 1，可能存在数值误差，请检查分组与参考集")
        efficiency_mask = np.asarray(
            meta_efficiencies >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return MetaFrontierResult(
            dmu_names=data.dmu_names,
            groups=list(data.groups),
            group_efficiencies=group_efficiencies,
            meta_efficiencies=meta_efficiencies,
            technology_gap_ratios=technology_gap_ratios,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(meta_efficiencies),
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _solve_radial(self, model_inputs: np.ndarray, outputs: np.ndarray,
                      reference_indices: np.ndarray, dmu_index: int) -> float:
        """求解第 dmu_index 个 DMU 的投入导向径向效率。

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）。
            outputs: (s, n) 期望产出。
            reference_indices: 参考集 DMU 列下标。
            dmu_index: 被评价 DMU 的列下标。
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
            error_context=f"共同前沿径向求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return float(solution.x[theta_column])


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
            model = MetaFrontierModel(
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
            description="共同前沿 Meta-frontier（投入导向径向）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python meta_frontier.py --demo\n"
                "  python meta_frontier.py data.xlsx --group-column 区域 --returns-to-scale vrs\n"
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
