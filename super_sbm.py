#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""超效率 SBM（Slack-Based Measure）数据包络分析脚本。

模型：
  1. 标准 SBM（Tone 2001，非导向）：效率得分 ρ ∈ (0, 1]，有效单元为 1；
  2. 超效率 SBM（Tone 2002，非导向）：对 ρ = 1 的单元，将其自身移出参考集
     后重解，并要求投影点不优于自身（x̄ ≥ x₀、ȳ ≤ y₀），得分 δ ≥ 1；非有效
     单元沿用标准 SBM 得分（两阶段法）；
  3. 非期望产出：按“投入方向”处理（并入投入块，越少越好），保证排序一致。

数据：CSV / Excel（.xlsx/.xlsm）均可；每个 DMU 一行；所有指标须为正数。
面板数据中 DMU 是“城市-年份”观测，可用多列自动拼接名称。
"""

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

# =============================== 用户配置区 ===============================
# 数据文件路径：支持 .csv / .xlsx / .xlsm；相对路径优先按当前工作目录，其次脚本所在目录解析
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0                                # Excel 工作表名或序号（0 开始）；CSV 忽略

# DMU 标识列：可多列，自动用 "-" 拼接为唯一名称；如 ["城市代码", "年份"] → "110000-2021"
# 若数据里已有一列唯一编号，写 DMU_COLUMNS = ["编号列名"] 即可
DMU_COLUMNS = ["城市代码", "年份"]

# 指标列名：按数据表的列名填写（三组变量分开设置）
INPUT_COLUMNS = ["资本投入", "劳动投入"]                 # 投入变量
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]          # 期望产出
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]          # 非期望产出（没有就写 []）

# 模型选项
RETURNS_TO_SCALE = "crs"     # "crs"=规模报酬不变，"vrs"=规模报酬可变
SCORE_MODE = "super"         # "super"=超效率（有效单元可 >1），"standard"=得分最大为 1
# 加权 SBM：None 表示等权（即标准/超效率 SBM）；给出时按组归一化到和为 1。
# INPUT_WEIGHTS 的顺序为 INPUT_COLUMNS + UNDESIRABLE_OUTPUT_COLUMNS，OUTPUT_WEIGHTS 对应 DESIRABLE_OUTPUT_COLUMNS。
INPUT_WEIGHTS = None
OUTPUT_WEIGHTS = None
RESULT_FILE = None           # 结果 CSV 输出路径，如 "dea_results.csv"；None 表示不导出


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
class SBMResult:
    """一次 DEA 求解的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]                     # DMU 名称
    final_scores: np.ndarray                 # 最终得分（按 score_mode 规则）
    standard_scores: np.ndarray              # 标准 SBM 得分（Tone 2001）
    super_efficiency_scores: np.ndarray      # 超效率 SBM 原始值（未计算处为 NaN）
    efficiency_mask: np.ndarray              # 是否 SBM 有效（bool）
    ranks: np.ndarray                        # 按最终得分的名次（并列取最小名次）
    input_slacks: np.ndarray                 # (n, m) 投入冗余（原单位）
    desirable_output_slacks: np.ndarray      # (n, g) 期望产出不足（原单位）
    undesirable_output_slacks: np.ndarray    # (n, b) 非期望产出冗余（原单位）
    returns_to_scale: str
    score_mode: str
    weighted: bool = False
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条可直接写 CSV 的记录。"""
        n_inputs = self.input_slacks.shape[1]
        n_desirable_outputs = self.desirable_output_slacks.shape[1]
        n_undesirable_outputs = self.undesirable_output_slacks.shape[1]
        if (len(column_names.input_columns) != n_inputs
                or len(column_names.desirable_output_columns) != n_desirable_outputs
                or len(column_names.undesirable_output_columns) != n_undesirable_outputs):
            raise ValueError("指标名称数量与松弛矩阵不匹配")

        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            raw_super_score = self.super_efficiency_scores[dmu_index]
            record = {
                "dmu": dmu_name,
                "final_score": round_score(self.final_scores[dmu_index]),
                "standard_sbm_score": round_score(self.standard_scores[dmu_index]),
                "super_efficiency_score": (
                    None if np.isnan(raw_super_score)
                    else round_score(raw_super_score)
                ),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            }
            for indicator_index, column_name in enumerate(column_names.input_columns):
                record[f"input_slack_{column_name}"] = round_score(
                    self.input_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(column_names.desirable_output_columns):
                record[f"desirable_output_slack_{column_name}"] = round_score(
                    self.desirable_output_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(column_names.undesirable_output_columns):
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
        if self.score_mode == "super":
            model_title = "超效率加权 SBM" if self.weighted else "超效率 SBM（Tone 2002）"
            score_mode_description = "前沿取值可超过 1"
        else:
            model_title = "标准加权 SBM" if self.weighted else "标准 SBM（Tone 2001）"
            score_mode_description = "前沿取值最大为 1"
        returns_to_scale_description = (
            "CRS 规模报酬不变" if self.returns_to_scale == "crs" else "VRS 规模报酬可变"
        )

        report_lines = [f"模型: {model_title} | {returns_to_scale_description} | {score_mode_description}"]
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

        table_header = ["DMU", "得分", "标准SBM", "超效率原值", "排名"]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            raw_super_score = self.super_efficiency_scores[dmu_index]
            table_rows.append([
                dmu_name,
                f"{self.final_scores[dmu_index]:.{SCORE_DECIMALS}f}",
                f"{self.standard_scores[dmu_index]:.{SCORE_DECIMALS}f}",
                "-" if np.isnan(raw_super_score) else f"{raw_super_score:.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"有效 DMU（标准 SBM = 1）共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        if self.score_mode == "super":
            report_lines.append(
                "说明: 超效率阶段有效单元得分 ≥ 1；得分为 1 表示未能进一步区分"
                "（弱有效或与其余单元共面）"
            )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        if self.weighted:
            report_lines.append("说明: 使用自定义权重（各指标组已归一化到和为 1）")
        report_lines.append(
            f"平均标准 SBM 得分: {float(np.mean(self.standard_scores)):.{SCORE_DECIMALS}f}"
        )
        if self.score_mode == "super" and np.any(self.efficiency_mask):
            average_super_efficiency = float(
                np.mean(self.super_efficiency_scores[self.efficiency_mask])
            )
            report_lines.append(
                f"有效单元平均超效率: {average_super_efficiency:.{SCORE_DECIMALS}f}"
                f"（{int(np.count_nonzero(self.efficiency_mask))} 个）"
            )
        report_lines.append("投入冗余 / 期望产出不足 / 非期望产出冗余可用 --result-file 导出 CSV 查看")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


@dataclass(frozen=True)
class SBMWeights:
    """加权 SBM 的投入块与期望产出权重。"""

    input_weights: Sequence[float] | None = None
    output_weights: Sequence[float] | None = None


class SBMModel:
    """标准 SBM（Tone 2001）与超效率 SBM（Tone 2002）求解器（非导向）。"""

    def __init__(self, returns_to_scale: str = "crs", score_mode: str = "super",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE,
                 weights: SBMWeights | None = None):
        returns_to_scale = returns_to_scale.lower()
        score_mode = score_mode.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if score_mode not in ("super", "standard"):
            raise ValueError("score_mode 只能取 'super' 或 'standard'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        weights = weights if weights is not None else SBMWeights()
        self.returns_to_scale = returns_to_scale
        self.score_mode = score_mode
        self.efficiency_tolerance = float(efficiency_tolerance)
        self.weights = weights
        self.input_weights = (
            None if weights.input_weights is None
            else np.asarray(weights.input_weights, dtype=float).ravel()
        )
        self.output_weights = (
            None if weights.output_weights is None
            else np.asarray(weights.output_weights, dtype=float).ravel()
        )

    def solve(self, data: DEAData) -> SBMResult:
        """执行两阶段求解：标准 SBM → 对有效 DMU 追加超效率 SBM。"""
        n_dmus = data.input_matrix.shape[1]
        if self.score_mode == "super" and n_dmus < 2:
            raise ValueError("超效率模式至少需要 2 个 DMU")
        n_inputs = data.input_matrix.shape[0]
        n_desirable_outputs = data.desirable_output_matrix.shape[0]
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]

        # 非期望产出并入投入块（"坏产出按投入处理"：越少越好）
        model_input_block = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable_outputs else data.input_matrix
        )
        model_input_weights, output_weights, weighted = self._resolve_weights(
            model_input_block.shape[0], n_desirable_outputs
        )

        standard_scores = np.empty(n_dmus)
        augmented_input_slacks = np.empty((n_dmus, n_inputs + n_undesirable_outputs))
        desirable_output_slacks = np.empty((n_dmus, n_desirable_outputs))
        for dmu_index in range(n_dmus):
            standard_score, input_slacks, output_slacks = self._solve_standard_sbm(
                model_input_block, data.desirable_output_matrix, dmu_index,
                model_input_weights, output_weights,
            )
            standard_scores[dmu_index] = standard_score
            augmented_input_slacks[dmu_index] = input_slacks
            desirable_output_slacks[dmu_index] = output_slacks

        efficiency_mask = np.asarray(
            standard_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        super_efficiency_scores = np.full(n_dmus, np.nan)
        notes: list[str] = []
        if weighted:
            notes.append("使用自定义权重（投入块与期望产出权重各自归一化到和为 1）")

        if self.score_mode == "super":
            final_scores = standard_scores.copy()
            for dmu_index in np.flatnonzero(efficiency_mask):
                raw_super_score = self._solve_super_sbm(
                    model_input_block, data.desirable_output_matrix, int(dmu_index),
                    model_input_weights, output_weights,
                )
                super_efficiency_scores[dmu_index] = raw_super_score
                if raw_super_score >= 1.0 - self.efficiency_tolerance:
                    final_scores[dmu_index] = raw_super_score
                else:
                    final_scores[dmu_index] = 1.0
                    notes.append(
                        f"有效 DMU '{data.dmu_names[dmu_index]}' 的超效率原始值 "
                        f"{raw_super_score:.6f} 小于 1，"
                        "理论上不应出现（数值误差），最终得分按 1.0 处理"
                    )
            ranks = assign_ranks_with_ties(final_scores)
        else:
            final_scores = np.minimum(standard_scores, 1.0)
            ranks = assign_ranks_with_ties(final_scores)

        return SBMResult(
            dmu_names=data.dmu_names,
            final_scores=final_scores,
            standard_scores=standard_scores,
            super_efficiency_scores=super_efficiency_scores,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            input_slacks=augmented_input_slacks[:, :n_inputs],
            desirable_output_slacks=desirable_output_slacks,
            undesirable_output_slacks=augmented_input_slacks[:, n_inputs:],
            returns_to_scale=self.returns_to_scale,
            score_mode=self.score_mode,
            weighted=weighted,
            notes=notes,
        )

    def _resolve_weights(self, n_model_inputs: int,
                         n_desirable_outputs: int) -> tuple[np.ndarray, np.ndarray, bool]:
        """解析并归一化投入块权重与期望产出权重。"""
        input_weights = self._normalize_weights(
            self.input_weights, n_model_inputs, "投入块权重"
        )
        output_weights = self._normalize_weights(
            self.output_weights, n_desirable_outputs, "期望产出权重"
        )
        return input_weights, output_weights, (
            self.input_weights is not None or self.output_weights is not None
        )

    @staticmethod
    def _normalize_weights(weights: np.ndarray | None, count: int,
                           label: str) -> np.ndarray:
        """校验一组权重并归一化到和为 1；None 表示等权。"""
        if weights is None:
            return np.full(count, 1.0 / count)
        if weights.size != count:
            raise ValueError(f"{label}数量 ({weights.size}) 与模型指标数 ({count}) 不一致")
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError(f"{label}必须全部为正数")
        return weights / weights.sum()

    def _solve_standard_sbm(self, model_inputs: np.ndarray, desirable_outputs: np.ndarray,
                            dmu_index: int, input_weights: np.ndarray,
                            output_weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的标准 SBM（Tone 2001）线性规划。

        分式规划经 Charnes-Cooper 变换后（变量 Λ = t·λ, S⁻ = t·s⁻, S⁺ = t·s⁺）：
            min  t - Σ_i w⁻_i·S⁻_i / x_io
            s.t. XΛ + S⁻ - t·x_o = 0
                 YΛ - S⁺ - t·y_o = 0
                 t + Σ_r w⁺_r·S⁺_r / y_ro = 1
                 ΣΛ - t = 0                         （仅 VRS）
                 Λ, S⁻, S⁺, t ≥ 0
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]

        scale_column = n_dmus + n_model_inputs + n_desirable_outputs
        n_variables = scale_column + 1
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[n_dmus:n_dmus + n_model_inputs] = (
            -input_weights / dmu_inputs
        )
        objective_coefficients[scale_column] = 1.0

        n_constraints = n_model_inputs + n_desirable_outputs + 1 + (
            1 if self.returns_to_scale == "vrs" else 0
        )
        constraint_matrix = np.zeros((n_constraints, n_variables))
        constraint_rhs = np.zeros(n_constraints)

        constraint_matrix[:n_model_inputs, :n_dmus] = model_inputs      # 投入约束
        constraint_matrix[np.arange(n_model_inputs),
                          n_dmus + np.arange(n_model_inputs)] = 1.0
        constraint_matrix[:n_model_inputs, scale_column] = -dmu_inputs

        output_rows = slice(n_model_inputs, n_model_inputs + n_desirable_outputs)
        constraint_matrix[output_rows, :n_dmus] = desirable_outputs     # 产出约束
        constraint_matrix[n_model_inputs + np.arange(n_desirable_outputs),
                          n_dmus + n_model_inputs + np.arange(n_desirable_outputs)] = -1.0
        constraint_matrix[output_rows, scale_column] = -dmu_outputs

        normalization_row = n_model_inputs + n_desirable_outputs
        constraint_matrix[normalization_row,
                          n_dmus + n_model_inputs:scale_column] = (
            output_weights / dmu_outputs
        )
        constraint_matrix[normalization_row, scale_column] = 1.0
        constraint_rhs[normalization_row] = 1.0

        if self.returns_to_scale == "vrs":                              # 凸性约束
            convexity_row = normalization_row + 1
            constraint_matrix[convexity_row, :n_dmus] = 1.0
            constraint_matrix[convexity_row, scale_column] = -1.0

        # 此类线性规划问题约束少、规模小；实测关闭 presolve 明显更快且结果一致
        solution = solve_linear_program(
            objective_coefficients,
            equality_matrix=constraint_matrix, equality_rhs=constraint_rhs,
            error_context=f"标准 SBM 求解失败（第 {dmu_index + 1} 个 DMU）",
        )

        scaling_factor = solution.x[scale_column]
        if scaling_factor <= MIN_SCALING_FACTOR:
            raise RuntimeError(
                f"标准 SBM 缩放因子 t 非正（第 {dmu_index + 1} 个 DMU），数据可能异常"
            )
        input_slacks = solution.x[n_dmus:n_dmus + n_model_inputs] / scaling_factor
        desirable_output_slacks = solution.x[
            n_dmus + n_model_inputs:scale_column
        ] / scaling_factor
        return float(solution.fun), input_slacks, desirable_output_slacks

    def _solve_super_sbm(self, model_inputs: np.ndarray, desirable_outputs: np.ndarray,
                         dmu_index: int, input_weights: np.ndarray,
                         output_weights: np.ndarray) -> float:
        """求解第 dmu_index 个 DMU 的超效率 SBM（Tone 2002）线性规划。

        将 DMU 移出参考集，并要求投影点不优于自身（x̄ ≥ x_o, ȳ ≤ y_o）。
        经 Charnes-Cooper 变换（变量 X̄ = t·x̄, Ȳ = t·ȳ, Λ = t·λ）：
            min  Σ_i w⁻_i·X̄_i / x_io
            s.t. X̄ ≥ X_{≠o}·Λ,   Ȳ ≤ Y_{≠o}·Λ
                 X̄ ≥ t·x_o,      Ȳ ≤ t·y_o            （自身水平约束）
                 Σ_r w⁺_r·Ȳ_r / y_ro = 1
                 ΣΛ - t = 0                           （仅 VRS）
                 X̄, Ȳ, Λ, t ≥ 0
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]

        other_dmu_mask = np.ones(n_dmus, dtype=bool)
        other_dmu_mask[dmu_index] = False
        other_inputs = model_inputs[:, other_dmu_mask]
        other_outputs = desirable_outputs[:, other_dmu_mask]
        n_other_dmus = n_dmus - 1

        is_vrs = self.returns_to_scale == "vrs"
        lambda_start_column = n_model_inputs + n_desirable_outputs
        scale_column = lambda_start_column + n_other_dmus
        n_variables = scale_column + 1

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[:n_model_inputs] = input_weights / dmu_inputs

        inequality_matrix = np.zeros((2 * n_model_inputs + 2 * n_desirable_outputs, n_variables))
        inequality_rhs = np.zeros(2 * n_model_inputs + 2 * n_desirable_outputs)

        inequality_matrix[:n_model_inputs, :n_model_inputs] = -np.eye(n_model_inputs)
        inequality_matrix[:n_model_inputs,
                          lambda_start_column:scale_column] = other_inputs

        output_rows = slice(n_model_inputs, n_model_inputs + n_desirable_outputs)
        inequality_matrix[output_rows,
                          n_model_inputs:n_model_inputs + n_desirable_outputs] = (
            np.eye(n_desirable_outputs)
        )
        inequality_matrix[output_rows,
                          lambda_start_column:scale_column] = -other_outputs

        anchor_input_rows = slice(n_model_inputs + n_desirable_outputs,
                                  2 * n_model_inputs + n_desirable_outputs)
        inequality_matrix[anchor_input_rows, :n_model_inputs] = -np.eye(n_model_inputs)
        inequality_matrix[np.arange(n_model_inputs + n_desirable_outputs,
                                    2 * n_model_inputs + n_desirable_outputs),
                          scale_column] = dmu_inputs

        anchor_output_rows = slice(2 * n_model_inputs + n_desirable_outputs,
                                   2 * n_model_inputs + 2 * n_desirable_outputs)
        inequality_matrix[anchor_output_rows,
                          n_model_inputs:n_model_inputs + n_desirable_outputs] = (
            np.eye(n_desirable_outputs)
        )
        inequality_matrix[np.arange(2 * n_model_inputs + n_desirable_outputs,
                                    2 * n_model_inputs + 2 * n_desirable_outputs),
                          scale_column] = -dmu_outputs

        equality_matrix = np.zeros((2 if is_vrs else 1, n_variables))
        equality_rhs = np.zeros(equality_matrix.shape[0])
        equality_matrix[0, n_model_inputs:n_model_inputs + n_desirable_outputs] = (
            output_weights / dmu_outputs
        )
        equality_rhs[0] = 1.0
        if is_vrs:
            equality_matrix[1, lambda_start_column:scale_column] = 1.0
            equality_matrix[1, scale_column] = -1.0

        # 此类线性规划问题约束少、规模小；实测关闭 presolve 明显更快且结果一致
        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"超效率 SBM 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return float(solution.fun)


def build_parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser(
        description="超效率 SBM（Tone 2002）与标准 SBM（Tone 2001）计算；不带参数时使用脚本配置区",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python super_sbm.py\n"
            "  python super_sbm.py data.xlsx --sheet Sheet1 --input-columns x1 x2 "
            "--desirable-output-columns y1 y2 --undesirable-output-columns b1 "
            "--result-file 结果.csv\n"
            "  python super_sbm.py --demo --returns-to-scale vrs\n"
        ),
    )
    DATA_COMMAND_LINE.add_arguments(argument_parser)
    argument_parser.add_argument("--returns-to-scale", "--rts",
                                 choices=("crs", "vrs"), default=None,
                                 help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
    argument_parser.add_argument("--score-mode", "--mode",
                                 choices=("super", "standard"), default=None,
                                 help="评分口径: super=可超过1, standard=最大为1；缺省用 SCORE_MODE")
    argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                 help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
    argument_parser.add_argument("--input-weights", nargs="+", type=float, metavar="权重",
                                 default=None,
                                 help="投入块权重（顺序：投入列 + 非期望产出列）；None 表示等权")
    argument_parser.add_argument("--output-weights", nargs="+", type=float, metavar="权重",
                                 default=None,
                                 help="期望产出权重；None 表示等权")
    return argument_parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prepared = DATA_COMMAND_LINE.prepare(args)
        returns_to_scale = (
            args.returns_to_scale if args.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        score_mode = (
            args.score_mode if args.score_mode is not None else SCORE_MODE
        )
        efficiency_tolerance = (
            args.tolerance if args.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        input_weights = (
            args.input_weights if args.input_weights is not None else INPUT_WEIGHTS
        )
        output_weights = (
            args.output_weights if args.output_weights is not None else OUTPUT_WEIGHTS
        )
        input_weights = tuple(input_weights) if input_weights is not None else None
        output_weights = tuple(output_weights) if output_weights is not None else None
        model = SBMModel(
            returns_to_scale=returns_to_scale,
            score_mode=score_mode,
            efficiency_tolerance=efficiency_tolerance,
            weights=SBMWeights(
                input_weights=input_weights,
                output_weights=output_weights,
            ),
        )
        result = model.solve(prepared.data)
    except (ValueError, RuntimeError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    print(result.render_report(
        prepared.column_names,
        source_description=prepared.source_description,
    ))
    if prepared.result_file:
        try:
            result.write_csv(prepared.result_file, prepared.column_names)
        except OSError as exc:
            print(f"错误: 无法写入 {prepared.result_file}: {exc}", file=sys.stderr)
            return 1
        print(f"\n结果已写入: {prepared.result_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
