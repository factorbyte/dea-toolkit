#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CCR/BCC 径向数据包络分析脚本。

模型：
  1. CCR（Charnes-Cooper-Rhodes 1978）：规模报酬不变（CRS）的径向模型；
  2. BCC（Banker-Charnes-Cooper 1984）：规模报酬可变（VRS）的径向模型；
  3. 导向：投入导向（给定产出，最小化投入）或产出导向（给定投入，最大化产出）；
  4. 评分口径：standard（得分最大为 1）或 super（有效单元可超过 1，
     将自身移出参考集后重解）；
  5. 非期望产出：按“投入方向”处理（并入投入块，越少越好）。

得分统一为“越大越好”：投入导向用 θ；产出导向用 1/φ（CSV 同时保留原始 φ）。
标准得分 ≤ 1；超效率得分 ≥ 1。VRS 径向超效率可能不可行，此时超效率列留空、
最终得分按 1.0 处理并给出提示。

结构：
  - 顶部【用户配置区】：数据路径、导向、规模报酬与指标变量；
  - dea_core.py              数据读取与校验、报表/CSV 辅助、线性规划求解；
  - RadialModel              CCR/BCC 两阶段求解；
  - RadialResult             结果、控制台报表与 CSV 导出；
  - CommandLineApplication   命令行应用入口。

用法：
  python radial_models.py                   # 使用文件顶部配置区
  python radial_models.py --demo            # 内置 4 城市 × 3 年示例
  python radial_models.py 数据.xlsx --orientation output --returns-to-scale vrs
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
ORIENTATION = "input"        # "input"=投入导向，"output"=产出导向
RETURNS_TO_SCALE = "crs"     # "crs"=规模报酬不变，"vrs"=规模报酬可变
SCORE_MODE = "super"         # "super"=超效率（有效单元可 >1），"standard"=得分最大为 1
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
class RadialResult:
    """一次径向 DEA 求解的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]                     # DMU 名称
    final_scores: np.ndarray                 # 最终得分（越大越好）
    standard_scores: np.ndarray              # 标准径向得分（≤ 1）
    super_efficiency_scores: np.ndarray      # 超效率得分（≥ 1；未计算或不可行为 NaN）
    standard_radial_values: np.ndarray       # 标准阶段原始值：投入导向 θ / 产出导向 φ
    super_radial_values: np.ndarray          # 超效率阶段原始值（未计算或不可行为 NaN）
    efficiency_mask: np.ndarray              # 是否标准径向有效（bool）
    super_feasible: np.ndarray               # 超效率线性规划是否求解成功（bool）
    ranks: np.ndarray                        # 按最终得分的名次（并列取最小名次）
    orientation: str
    returns_to_scale: str
    score_mode: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条可直接写 CSV 的记录。

        返回:
            list[dict]，含得分、排名、原始径向值与超效率可行性标记
        """
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            super_score = self.super_efficiency_scores[dmu_index]
            super_radial_value = self.super_radial_values[dmu_index]
            records.append({
                "dmu": dmu_name,
                "final_score": round_score(self.final_scores[dmu_index]),
                "standard_score": round_score(self.standard_scores[dmu_index]),
                "super_efficiency_score": (
                    None if np.isnan(super_score) else round_score(super_score)
                ),
                "standard_radial_value": round_score(self.standard_radial_values[dmu_index]),
                "super_radial_value": (
                    None if np.isnan(super_radial_value) else round_score(super_radial_value)
                ),
                "super_feasible": int(self.super_feasible[dmu_index]),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            })
        return records

    def write_csv(self, path: str) -> None:
        """写出 UTF-8-BOM 编码的结果 CSV。

        参数:
            path: 输出文件路径
        副作用:
            创建或覆盖 path 指向的文件
        """
        write_csv_records(path, self.to_records())

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。

        参数:
            column_names: 报表中展示的变量名（投入/期望产出/非期望产出）
            source_description: 数据来源描述，可为 None
        返回:
            多行报表字符串
        """
        model_name = "CCR" if self.returns_to_scale == "crs" else "BCC"
        model_title = f"超效率 {model_name} 径向模型" if self.score_mode == "super" \
            else f"{model_name} 径向模型（标准）"
        orientation_description = "投入导向" if self.orientation == "input" else "产出导向"
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )
        score_mode_description = (
            "前沿取值可超过 1" if self.score_mode == "super" else "前沿取值最大为 1"
        )

        report_lines = [
            f"模型: {model_title}（{orientation_description}） | "
            f"{returns_to_scale_description} | {score_mode_description}"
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

        table_header = ["DMU", "得分", "标准径向", "超效率得分", "排名"]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            super_score = self.super_efficiency_scores[dmu_index]
            table_rows.append([
                dmu_name,
                f"{self.final_scores[dmu_index]:.{SCORE_DECIMALS}f}",
                f"{self.standard_scores[dmu_index]:.{SCORE_DECIMALS}f}",
                "-" if np.isnan(super_score) else f"{super_score:.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU（标准径向得分 = 1）共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        if self.orientation == "output":
            report_lines.append("说明: 产出导向原始值为 φ，得分 = 1/φ（越大越好）")
        if self.score_mode == "super":
            report_lines.append(
                "说明: 超效率阶段有效单元得分 ≥ 1；得分为 1 表示未能进一步区分"
            )
        if self.score_mode == "super":
            infeasible_count = int(
                np.count_nonzero(self.efficiency_mask & ~self.super_feasible)
            )
            if infeasible_count:
                report_lines.append(
                    f"说明: {infeasible_count} 个有效 DMU 的径向超效率不可行，"
                    "最终得分按 1.0 处理；建议改用 CRS 或超效率 SBM"
                )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.append(
            f"平均标准径向得分: {float(np.mean(self.standard_scores)):.{SCORE_DECIMALS}f}"
        )
        feasible_efficient_mask = self.efficiency_mask & self.super_feasible
        if self.score_mode == "super" and np.any(feasible_efficient_mask):
            average_super_efficiency = float(
                np.mean(self.super_efficiency_scores[feasible_efficient_mask])
            )
            report_lines.append(
                f"有效单元平均超效率: {average_super_efficiency:.{SCORE_DECIMALS}f}"
                f"（{int(np.count_nonzero(feasible_efficient_mask))} 个可行）"
            )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


class RadialModel:
    """CCR/BCC 径向模型求解器（投入或产出导向，可选超效率）。

    参数:
        orientation: "input"（投入导向）或 "output"（产出导向）
        returns_to_scale: "crs"（规模报酬不变）或 "vrs"（规模报酬可变）
        score_mode: "super"（有效单元可超过 1）或 "standard"（最大为 1）
        efficiency_tolerance: 判定 DMU 是否有效的容差
    """

    def __init__(self, orientation: str = "input", returns_to_scale: str = "crs",
                 score_mode: str = "super",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        orientation = orientation.lower()
        returns_to_scale = returns_to_scale.lower()
        score_mode = score_mode.lower()
        if orientation not in ("input", "output"):
            raise ValueError("orientation 只能取 'input' 或 'output'")
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if score_mode not in ("super", "standard"):
            raise ValueError("score_mode 只能取 'super' 或 'standard'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.orientation = orientation
        self.returns_to_scale = returns_to_scale
        self.score_mode = score_mode
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> RadialResult:
        """执行两阶段求解：标准径向模型 → 对有效 DMU 追加超效率模型。

        参数:
            data: 已完成 IO 校验的 DEAData
        返回:
            RadialResult（得分、排名、原始值与提示）
        """
        n_dmus = data.input_matrix.shape[1]
        if self.score_mode == "super" and n_dmus < 2:
            raise ValueError("超效率模式至少需要 2 个 DMU")
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]

        # 非期望产出并入投入块（"坏产出按投入处理"：越少越好）
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable_outputs else data.input_matrix
        )
        desirable_outputs = data.desirable_output_matrix

        standard_scores = np.empty(n_dmus)
        standard_radial_values = np.empty(n_dmus)
        for dmu_index in range(n_dmus):
            score, radial_value = self._solve_standard_efficiency(
                model_inputs, desirable_outputs, dmu_index
            )
            standard_scores[dmu_index] = score
            standard_radial_values[dmu_index] = radial_value

        efficiency_mask = np.asarray(
            standard_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        super_efficiency_scores = np.full(n_dmus, np.nan)
        super_radial_values = np.full(n_dmus, np.nan)
        super_feasible = np.zeros(n_dmus, dtype=bool)
        notes: list[str] = []

        if self.score_mode == "super":
            final_scores = standard_scores.copy()
            for dmu_index in np.flatnonzero(efficiency_mask):
                feasible, super_score, super_radial_value, failure_message = (
                    self._solve_super_efficiency(
                        model_inputs, desirable_outputs, int(dmu_index)
                    )
                )
                if not feasible:
                    final_scores[dmu_index] = 1.0
                    note = (
                        f"有效 DMU '{data.dmu_names[dmu_index]}' 的径向超效率不可行"
                        f"（{self.returns_to_scale}），最终得分按 1.0 处理"
                    )
                    notes.append(
                        f"{note}：{failure_message}" if failure_message else note
                    )
                    continue
                super_feasible[dmu_index] = True
                super_efficiency_scores[dmu_index] = super_score
                super_radial_values[dmu_index] = super_radial_value
                if super_score >= 1.0 - self.efficiency_tolerance:
                    final_scores[dmu_index] = super_score
                else:
                    final_scores[dmu_index] = 1.0
                    notes.append(
                        f"有效 DMU '{data.dmu_names[dmu_index]}' 的超效率得分 "
                        f"{super_score:.6f} 小于 1，理论上不应出现（数值误差），"
                        "最终得分按 1.0 处理"
                    )
            ranks = assign_ranks_with_ties(final_scores)
        else:
            final_scores = np.minimum(standard_scores, 1.0)
            ranks = assign_ranks_with_ties(final_scores)

        return RadialResult(
            dmu_names=data.dmu_names,
            final_scores=final_scores,
            standard_scores=standard_scores,
            super_efficiency_scores=super_efficiency_scores,
            standard_radial_values=standard_radial_values,
            super_radial_values=super_radial_values,
            efficiency_mask=efficiency_mask,
            super_feasible=super_feasible,
            ranks=ranks,
            orientation=self.orientation,
            returns_to_scale=self.returns_to_scale,
            score_mode=self.score_mode,
            notes=notes,
        )

    def _solve_standard_efficiency(self, model_inputs: np.ndarray,
                                   desirable_outputs: np.ndarray,
                                   dmu_index: int) -> tuple[float, float]:
        """求解第 dmu_index 个 DMU 的标准 CCR/BCC 径向线性规划。

        投入导向： min θ, Xλ ≤ θx_o, Yλ ≥ y_o, Σλ = 1（仅 VRS）
        产出导向： max φ, Xλ ≤ x_o, Yλ ≥ φy_o, Σλ = 1（仅 VRS）
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            dmu_index: 被评价 DMU 的列下标
        返回:
            (normalized_score, radial_value)；投入导向为 (θ, θ)，产出导向为 (1/φ, φ)
        """
        n_inputs, n_dmus = model_inputs.shape
        n_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]
        n_variables = n_dmus + 1

        objective_coefficients = np.zeros(n_variables)
        inequality_matrix = np.zeros((n_inputs + n_outputs, n_variables))
        inequality_rhs = np.zeros(n_inputs + n_outputs)
        inequality_matrix[:n_inputs, :n_dmus] = model_inputs
        inequality_matrix[n_inputs:, :n_dmus] = -desirable_outputs
        equality_matrix, equality_rhs = self._build_convexity_constraint(n_variables, n_dmus)

        if self.orientation == "input":
            objective_coefficients[n_dmus] = 1.0
            inequality_matrix[:n_inputs, n_dmus] = -dmu_inputs
            inequality_rhs[n_inputs:] = -dmu_outputs
            solution = solve_linear_program(
                objective_coefficients,
                inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
                equality_matrix=equality_matrix, equality_rhs=equality_rhs,
                error_context=f"投入导向径向模型求解失败（第 {dmu_index + 1} 个 DMU）",
            )
            theta = float(solution.x[n_dmus])
            return theta, theta

        objective_coefficients[n_dmus] = -1.0
        inequality_matrix[n_inputs:, n_dmus] = dmu_outputs
        inequality_rhs[:n_inputs] = dmu_inputs
        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"产出导向径向模型求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        phi = float(solution.x[n_dmus])
        if phi <= MIN_SCALING_FACTOR:
            raise RuntimeError(
                f"产出导向径向模型扩张因子 φ 非正（第 {dmu_index + 1} 个 DMU），数据可能异常"
            )
        return 1.0 / phi, phi

    def _solve_super_efficiency(self, model_inputs: np.ndarray,
                                desirable_outputs: np.ndarray,
                                dmu_index: int) -> tuple[bool, float, float, str]:
        """求解第 dmu_index 个 DMU 的超效率径向线性规划（自身移出参考集）。

        投入导向： min θ, X_{≠o}λ ≤ θx_o, Y_{≠o}λ ≥ y_o, Σλ = 1（仅 VRS）
        产出导向： max φ, X_{≠o}λ ≤ x_o, Y_{≠o}λ ≥ φy_o, Σλ = 1（仅 VRS）
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            dmu_index: 被评价 DMU 的列下标
        返回:
            (是否可行, 归一化超效率得分, 原始径向值, 失败信息)；不可行时前两项为
            False/NaN，失败信息来自求解器
        """
        n_inputs, n_dmus = model_inputs.shape
        n_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]

        other_dmu_mask = np.ones(n_dmus, dtype=bool)
        other_dmu_mask[dmu_index] = False
        other_inputs = model_inputs[:, other_dmu_mask]
        other_outputs = desirable_outputs[:, other_dmu_mask]
        n_other_dmus = n_dmus - 1
        n_variables = n_other_dmus + 1

        objective_coefficients = np.zeros(n_variables)
        inequality_matrix = np.zeros((n_inputs + n_outputs, n_variables))
        inequality_rhs = np.zeros(n_inputs + n_outputs)
        inequality_matrix[:n_inputs, :n_other_dmus] = other_inputs
        inequality_matrix[n_inputs:, :n_other_dmus] = -other_outputs
        equality_matrix, equality_rhs = self._build_convexity_constraint(
            n_variables, n_other_dmus
        )

        if self.orientation == "input":
            objective_coefficients[n_other_dmus] = 1.0
            inequality_matrix[:n_inputs, n_other_dmus] = -dmu_inputs
            inequality_rhs[n_inputs:] = -dmu_outputs
            solution = solve_linear_program(
                objective_coefficients,
                inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
                equality_matrix=equality_matrix, equality_rhs=equality_rhs,
                error_context=f"投入导向径向超效率求解失败（第 {dmu_index + 1} 个 DMU）",
                require_success=False,
            )
            if not solution.success:
                return False, float("nan"), float("nan"), solution.message
            theta = float(solution.x[n_other_dmus])
            return True, theta, theta, ""

        objective_coefficients[n_other_dmus] = -1.0
        inequality_matrix[n_inputs:, n_other_dmus] = dmu_outputs
        inequality_rhs[:n_inputs] = dmu_inputs
        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"产出导向径向超效率求解失败（第 {dmu_index + 1} 个 DMU）",
            require_success=False,
        )
        if not solution.success:
            return False, float("nan"), float("nan"), solution.message
        phi = float(solution.x[n_other_dmus])
        if phi <= MIN_SCALING_FACTOR:
            return False, float("nan"), phi, "产出导向超效率扩张因子 φ 过小"
        return True, 1.0 / phi, phi, ""

    def _build_convexity_constraint(
        self, n_variables: int, n_lambdas: int
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """构造 VRS 凸性约束 Σλ = 1；CRS 时返回 (None, None)。

        参数:
            n_variables: 决策变量总数
            n_lambdas: λ 变量个数
        返回:
            (equality_matrix, equality_rhs)
        """
        if self.returns_to_scale == "crs":
            return None, None
        equality_matrix = np.zeros((1, n_variables))
        equality_matrix[0, :n_lambdas] = 1.0
        return equality_matrix, np.array([1.0])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    orientation: str
    returns_to_scale: str
    score_mode: str
    efficiency_tolerance: float
    result_file: str | None
    source_description: str


class CommandLineApplication:
    """命令行应用入口：解析参数（缺省回落到文件顶部配置区），执行 DEA 并输出结果。"""

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """执行一次完整流程。

        参数:
            argv: 命令行参数列表；None 表示读取 sys.argv
        返回:
            退出码（0 成功；1 数据/求解/写出失败）
        副作用:
            stdout 打印报表；stderr 打印错误；按需写出结果 CSV
        """
        argument_parser = cls._create_argument_parser()
        arguments = argument_parser.parse_args(argv)
        try:
            prepared_run = cls._prepare_run(arguments)
            model = RadialModel(
                orientation=prepared_run.orientation,
                returns_to_scale=prepared_run.returns_to_scale,
                score_mode=prepared_run.score_mode,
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
        """构造命令行参数解析器。

        返回:
            argparse 解析器；所有缺省值由 _prepare_run 回落到顶部配置区
        """
        argument_parser = argparse.ArgumentParser(
            description="CCR/BCC 径向数据包络分析（投入/产出导向，可选超效率）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python radial_models.py\n"
                "  python radial_models.py data.xlsx --orientation output "
                "--returns-to-scale vrs --result-file 结果.csv\n"
                "  python radial_models.py --demo --orientation input\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--orientation", "--orient",
                                     choices=("input", "output"), default=None,
                                     help="模型导向: input=投入导向, output=产出导向；"
                                          "缺省用 ORIENTATION")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--score-mode", "--mode",
                                     choices=("super", "standard"), default=None,
                                     help="评分口径: super=可超过1, standard=最大为1；缺省用 SCORE_MODE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。

        参数:
            arguments: argparse 解析结果
        返回:
            本次运行的全部输入与输出设置
        """
        orientation = arguments.orientation if arguments.orientation is not None else ORIENTATION
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        score_mode = (
            arguments.score_mode if arguments.score_mode is not None else SCORE_MODE
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            orientation=orientation,
            returns_to_scale=returns_to_scale,
            score_mode=score_mode,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
