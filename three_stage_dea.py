#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三阶段 DEA（Fried et al. 2002）：DEA + SFA 调整 + DEA。

流程：
  1. 阶段 1：对原始投入/期望产出做投入导向径向 DEA，得到效率与投入总松弛
       s_ij = x_ij - X_i·λ_j；
  2. 阶段 2：对每个投入的松弛做随机前沿回归
       s_ij = z_j·β_i + v_ij + u_ij,  u_ij ≥ 0
     其中 v 为统计噪声、u 为管理无效率；用半正态 SFA 的 MLE 估计，
     并按条件期望分解 v 与 u；
  3. 阶段 3：把每个投入向上调整到“最差环境 + 最差运气”：
       x^A_ij = x_ij + [max_j f_i(z_j) - f_i(z_j)]
                      + [max_j v̂_ij - v̂_ij]
     再用调整后的投入重跑相同的径向 DEA。

当前实现：投入导向、CRS/VRS 可选；非期望产出不进入三阶段模型（报表提示忽略）。

结构：
  - 顶部【用户配置区】：数据路径、环境变量与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - ThreeStageModel  三阶段 DEA 与 SFA；
  - ThreeStageResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python three_stage_dea.py                    # 使用文件顶部配置区
  python three_stage_dea.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = []          # 三阶段模型暂不纳入非期望产出
ENVIRONMENT_COLUMNS = ["产业结构"]

RETURNS_TO_SCALE = "vrs"     # "crs" 或 "vrs"
RESULT_FILE = None           # 结果 CSV 输出路径；None 表示不导出
# ==========================================================================

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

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
        environment_columns=tuple(ENVIRONMENT_COLUMNS),
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class ThreeStageResult:
    """三阶段 DEA 结果。"""

    dmu_names: list[str]
    stage1_scores: np.ndarray
    stage3_scores: np.ndarray
    stage1_input_slacks: np.ndarray
    adjusted_inputs: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            record: dict[str, object] = {
                "dmu": dmu_name,
                "stage1_score": round_score(self.stage1_scores[dmu_index]),
                "stage3_score": round_score(self.stage3_scores[dmu_index]),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            }
            for indicator_index, name in enumerate(column_names.input_columns):
                record[f"stage1_input_slack_{name}"] = round_score(
                    self.stage1_input_slacks[dmu_index, indicator_index]
                )
                record[f"adjusted_input_{name}"] = round_score(
                    self.adjusted_inputs[indicator_index, dmu_index]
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
            f"模型: 三阶段 DEA（Fried et al. 2002） | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"投入: {'、'.join(column_names.input_columns)} | "
            f"期望产出: {'、'.join(column_names.desirable_output_columns)} | "
            f"环境变量: {'、'.join(column_names.environment_columns)}"
        )
        report_lines.append(f"DMU 数: {len(self.dmu_names)}")
        report_lines.append("")

        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            table_rows.append([
                dmu_name,
                f"{round_score(self.stage1_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.stage3_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(
            ["DMU", "阶段1得分", "阶段3得分", "排名"], table_rows
        ))
        report_lines.append("")

        efficient_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"调整后有效 DMU 共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 阶段 2 对投入松弛做半正态 SFA，阶段 3 将投入向上调整到"
            "最差环境与最差运气后重跑 DEA；结果为管理效率"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 三阶段模型暂未纳入非期望产出")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class ThreeStageModel:
    """三阶段 DEA 求解器。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定有效性的容差
    """

    def __init__(self, returns_to_scale: str = "vrs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> ThreeStageResult:
        """执行三阶段 DEA。

        处理逻辑：阶段 1 径向 DEA → 对每个投入的松弛做 SFA → 调整投入 →
        阶段 3 径向 DEA。

        参数:
            data: 含环境变量矩阵的 DEAData。

        返回:
            ThreeStageResult。

        副作用:
            无；阶段 1/3 各 n 个 LP，阶段 2 每个投入一次 SFA。
        """
        if data.environment_matrix.shape[0] == 0:
            raise ValueError("三阶段 DEA 至少需要 1 个环境变量列")
        X = data.input_matrix
        Y = data.desirable_output_matrix
        Z = data.environment_matrix.T
        n_dmus = X.shape[1]
        n_inputs = X.shape[0]

        stage1_scores = np.empty(n_dmus)
        input_slacks = np.empty((n_dmus, n_inputs))
        for dmu_index in range(n_dmus):
            score, slacks = self._solve_radial(X, Y, dmu_index)
            stage1_scores[dmu_index] = score
            input_slacks[dmu_index] = slacks

        adjusted_inputs = X.copy()
        for input_index in range(n_inputs):
            slope, intercept, noise = self._fit_sfa(
                input_slacks[:, input_index], Z
            )
            frontier = intercept + Z @ slope
            adjusted_inputs[input_index] = X[input_index] + (
                np.max(frontier) - frontier
            ) + (np.max(noise) - noise)

        stage3_scores = np.empty(n_dmus)
        for dmu_index in range(n_dmus):
            score, _ = self._solve_radial(adjusted_inputs, Y, dmu_index)
            stage3_scores[dmu_index] = score

        efficiency_mask = np.asarray(
            stage3_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        notes: list[str] = []
        if data.undesirable_output_matrix.shape[0]:
            notes.append("三阶段模型暂未纳入非期望产出；当前期非期望产出已被忽略")
        return ThreeStageResult(
            dmu_names=data.dmu_names,
            stage1_scores=stage1_scores,
            stage3_scores=stage3_scores,
            stage1_input_slacks=input_slacks,
            adjusted_inputs=adjusted_inputs,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(stage3_scores),
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _solve_radial(self, X: np.ndarray, Y: np.ndarray, dmu_index: int
                      ) -> tuple[float, np.ndarray]:
        """求解投入导向径向 DEA，返回效率 θ 与投入总松弛。"""
        n_inputs, n_dmus = X.shape
        n_outputs = Y.shape[0]
        n_variables = n_dmus + 1
        theta_column = n_dmus
        x_o = X[:, dmu_index]
        y_o = Y[:, dmu_index]

        objective = np.zeros(n_variables)
        objective[theta_column] = 1.0
        inequality_matrix = np.zeros((n_inputs + n_outputs, n_variables))
        inequality_matrix[:n_inputs, :n_dmus] = X
        inequality_matrix[:n_inputs, theta_column] = -x_o
        inequality_matrix[n_inputs:, :n_dmus] = -Y
        inequality_rhs = np.zeros(n_inputs + n_outputs)
        inequality_rhs[n_inputs:] = -y_o

        equality_matrix = None
        equality_rhs = None
        if self.returns_to_scale == "vrs":
            equality_matrix = np.zeros((1, n_variables))
            equality_matrix[0, :n_dmus] = 1.0
            equality_rhs = np.array([1.0])

        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"三阶段径向 DEA 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        lambdas = solution.x[:n_dmus]
        total_slacks = np.maximum(x_o - X @ lambdas, 0.0)
        return float(solution.x[theta_column]), total_slacks

    def _fit_sfa(self, slacks: np.ndarray, environment: np.ndarray
                 ) -> tuple[np.ndarray, float, np.ndarray]:
        """估计半正态随机前沿并返回环境斜率、截距与噪声。

        模型：s = intercept + Z·slope + v + u, u≥0，u~half-normal，
        v~normal；用 MLE 估计，返回 v̂。
        """
        n_observations = slacks.shape[0]
        design = np.column_stack([np.ones(n_observations), environment])
        ols_coefficients, *_ = np.linalg.lstsq(design, slacks, rcond=None)
        residuals = slacks - design @ ols_coefficients
        variance = float(np.var(residuals))
        initial_scale = np.sqrt(max(variance, 1e-8) / 2.0)

        def negative_log_likelihood(parameters: np.ndarray) -> float:
            coefficients = parameters[:design.shape[1]]
            log_sigma_u, log_sigma_v = parameters[-2], parameters[-1]
            sigma_u = np.exp(log_sigma_u)
            sigma_v = np.exp(log_sigma_v)
            sigma2 = sigma_u ** 2 + sigma_v ** 2
            epsilon = slacks - design @ coefficients
            lam = sigma_u / sigma_v
            standardized = epsilon / np.sqrt(sigma2)
            log_likelihood = np.sum(
                np.log(2.0) - 0.5 * np.log(sigma2)
                + norm.logpdf(standardized)
                + norm.logcdf(-standardized * lam)
            )
            return -log_likelihood

        initial_parameters = np.concatenate([
            ols_coefficients,
            [np.log(max(initial_scale, 1e-8)), np.log(max(initial_scale, 1e-8))],
        ])
        bounds = [(None, None)] * design.shape[1] + [(-20.0, 20.0), (-20.0, 20.0)]
        result = minimize(
            negative_log_likelihood, initial_parameters, method="L-BFGS-B",
            bounds=bounds,
        )
        if not result.success:
            raise RuntimeError(f"SFA 估计失败: {result.message}")
        coefficients = result.x[:design.shape[1]]
        sigma_u = float(np.exp(result.x[-2]))
        sigma_v = float(np.exp(result.x[-1]))
        sigma2 = sigma_u ** 2 + sigma_v ** 2
        epsilon = slacks - design @ coefficients
        mu_star = epsilon * sigma_u ** 2 / sigma2
        sigma_star = sigma_u * sigma_v / np.sqrt(sigma2)
        if sigma_star <= 1e-12:
            inefficiency = np.maximum(mu_star, 0.0)
        else:
            ratio = norm.pdf(mu_star / sigma_star) / np.maximum(
                norm.cdf(mu_star / sigma_star), 1e-300
            )
            inefficiency = np.maximum(mu_star + sigma_star * ratio, 0.0)
        noise = epsilon - inefficiency
        return coefficients[1:], float(coefficients[0]), noise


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
            model = ThreeStageModel(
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
            description="三阶段 DEA（DEA + SFA 调整 + DEA）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python three_stage_dea.py --demo\n"
                "  python three_stage_dea.py data.xlsx --environment-columns 产业结构\n"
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
