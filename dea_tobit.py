#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DEA-Tobit：效率得分对环境变量的截断回归。

第一步：用投入导向径向 DEA（CRS/VRS）计算效率 θ∈(0,1]；
第二步：以 θ 为因变量、环境变量为自变量做上限为 1 的 Tobit MLE：
    θ_i = z_i·β + ε_i,  ε_i ~ N(0, σ²)
    观测 θ_i = 1 视为在 1 处右截断。
非期望产出按投入方向并入投入块（由 RadialModel 处理）。

结构：
  - 顶部【用户配置区】：数据路径、环境变量与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助；
  - radial_models.RadialModel  第一阶段 DEA；
  - TobitModel       Tobit MLE 与标准误；
  - TobitResult      结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python dea_tobit.py                    # 使用文件顶部配置区
  python dea_tobit.py --demo             # 内置 4 城市 × 3 年示例
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]
ENVIRONMENT_COLUMNS = ["产业结构"]

RETURNS_TO_SCALE = "vrs"     # "crs" 或 "vrs"
CENSOR_LIMIT = 1.0           # 效率得分的右截断点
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
    format_table,
    round_score,
    write_csv_records,
)
from radial_models import RadialModel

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
class TobitResult:
    """DEA-Tobit 结果。"""

    variable_names: list[str]
    coefficients: np.ndarray
    standard_errors: np.ndarray
    z_values: np.ndarray
    p_values: np.ndarray
    sigma: float
    efficiencies: np.ndarray
    censored_count: int
    censor_limit: float
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个回归系数展开成一条 CSV 记录。"""
        records = []
        for index, name in enumerate(self.variable_names):
            records.append({
                "variable": name,
                "coefficient": round_score(self.coefficients[index]),
                "standard_error": round_score(self.standard_errors[index]),
                "z_value": round_score(self.z_values[index]),
                "p_value": round_score(self.p_values[index]),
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
            f"模型: DEA-Tobit | {returns_to_scale_description} | "
            f"右截断点 {self.censor_limit}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"环境变量: {'、'.join(column_names.environment_columns)} | "
            f"DMU 数: {len(self.efficiencies)} | 截断观测: {self.censored_count}"
        )
        report_lines.append("")

        table_rows = []
        for index, name in enumerate(self.variable_names):
            table_rows.append([
                name,
                f"{round_score(self.coefficients[index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.standard_errors[index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.z_values[index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.p_values[index]):.{SCORE_DECIMALS}f}",
            ])
        report_lines.append(format_table(
            ["变量", "系数", "标准误", "z", "p"], table_rows
        ))
        report_lines.append("")
        report_lines.append(f"sigma: {round_score(self.sigma):.{SCORE_DECIMALS}f}")
        report_lines.append(
            "说明: 第一阶段为投入导向径向 DEA；第二阶段为上限 1 的 Tobit MLE"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class TobitModel:
    """DEA-Tobit 求解器。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        censor_limit: 效率得分的右截断点
        efficiency_tolerance: 用于识别截断观测的容差
    """

    def __init__(self, returns_to_scale: str = "vrs",
                 censor_limit: float = 1.0,
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if censor_limit <= 0:
            raise ValueError("censor_limit 必须为正数")
        self.returns_to_scale = returns_to_scale
        self.censor_limit = float(censor_limit)
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData,
              column_names: ColumnNames | None = None) -> TobitResult:
        """执行两阶段 DEA-Tobit。

        参数:
            data: 含环境变量矩阵的 DEAData。
            column_names: 可选列名，用于报告中的环境变量名称。

        返回:
            TobitResult。

        副作用:
            无；第一阶段 n 个径向 LP，第二阶段一次 Tobit MLE。
        """
        if data.environment_matrix.shape[0] == 0:
            raise ValueError("DEA-Tobit 至少需要 1 个环境变量列")
        radial_model = RadialModel(
            orientation="input",
            returns_to_scale=self.returns_to_scale,
            score_mode="standard",
            efficiency_tolerance=self.efficiency_tolerance,
        )
        efficiencies = radial_model.solve(data).standard_scores
        design = np.column_stack([
            np.ones(data.input_matrix.shape[1]), data.environment_matrix.T
        ])
        environment_names = (
            list(column_names.environment_columns)
            if column_names is not None and column_names.environment_columns
            else [f"环境变量{index + 1}"
                  for index in range(data.environment_matrix.shape[0])]
        )
        if len(environment_names) != data.environment_matrix.shape[0]:
            raise ValueError("环境变量列名数量与矩阵行数不一致")
        variable_names = ["常数项", *environment_names]
        coefficients, standard_errors, z_values, p_values, sigma, notes = (
            self._fit_tobit(efficiencies, design)
        )
        censored_count = int(np.count_nonzero(
            efficiencies >= self.censor_limit - self.efficiency_tolerance
        ))
        return TobitResult(
            variable_names=variable_names,
            coefficients=coefficients,
            standard_errors=standard_errors,
            z_values=z_values,
            p_values=p_values,
            sigma=sigma,
            efficiencies=efficiencies,
            censored_count=censored_count,
            censor_limit=self.censor_limit,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _fit_tobit(self, y: np.ndarray, design: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, list[str]]:
        """拟合右截断 Tobit，并返回系数、标准误、z、p、sigma 与提示。"""
        y = np.asarray(y, dtype=float)
        n_parameters = design.shape[1]
        initial_coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual_std = float(np.std(y - design @ initial_coefficients, ddof=1))
        initial_sigma = max(residual_std, 1e-3)
        censored = y >= self.censor_limit - self.efficiency_tolerance
        observed = ~censored
        observed_y = y[observed]
        observed_design = design[observed]
        censored_design = design[censored]
        observed_count = int(np.count_nonzero(observed))
        notes: list[str] = []
        if observed_count < n_parameters:
            notes.append("非截断观测不足，Tobit 估计可能不稳定")

        def negative_log_likelihood(parameters: np.ndarray) -> float:
            coefficients = parameters[:n_parameters]
            sigma = np.exp(parameters[-1])
            log_likelihood = 0.0
            if observed_count:
                standardized = (
                    observed_y - observed_design @ coefficients
                ) / sigma
                log_likelihood += float(np.sum(
                    -np.log(sigma) + norm.logpdf(standardized)
                ))
            if np.any(censored):
                upper = (
                    self.censor_limit - censored_design @ coefficients
                ) / sigma
                log_likelihood += float(np.sum(norm.logsf(upper)))
            return -log_likelihood

        result = minimize(
            negative_log_likelihood,
            np.concatenate([initial_coefficients, [np.log(initial_sigma)]]),
            method="L-BFGS-B",
            bounds=[(None, None)] * n_parameters + [(-20.0, 20.0)],
        )
        if not result.success:
            raise RuntimeError(f"Tobit 估计失败: {result.message}")
        coefficients = result.x[:n_parameters]
        sigma = float(np.exp(result.x[-1]))
        standard_errors, z_values, p_values = self._standard_errors(
            coefficients, sigma, negative_log_likelihood
        )
        return coefficients, standard_errors, z_values, p_values, sigma, notes

    @staticmethod
    def _standard_errors(coefficients: np.ndarray, sigma: float,
                         negative_log_likelihood) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """用数值 Hessian 计算渐近标准误、z 与双侧 p 值。"""
        parameters = np.concatenate([coefficients, [np.log(sigma)]])
        n_parameters = parameters.size
        hessian = np.zeros((n_parameters, n_parameters))
        step = 1e-4
        for row in range(n_parameters):
            for column in range(n_parameters):
                plus_plus = parameters.copy()
                plus_minus = parameters.copy()
                minus_plus = parameters.copy()
                minus_minus = parameters.copy()
                plus_plus[row] += step
                plus_plus[column] += step
                plus_minus[row] += step
                plus_minus[column] -= step
                minus_plus[row] -= step
                minus_plus[column] += step
                minus_minus[row] -= step
                minus_minus[column] -= step
                hessian[row, column] = (
                    negative_log_likelihood(plus_plus)
                    - negative_log_likelihood(plus_minus)
                    - negative_log_likelihood(minus_plus)
                    + negative_log_likelihood(minus_minus)
                ) / (4.0 * step ** 2)
        try:
            covariance = np.linalg.inv(hessian)
            standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        except np.linalg.LinAlgError:
            standard_errors = np.full(n_parameters, np.nan)
        z_values = coefficients / standard_errors[:coefficients.size]
        p_values = 2.0 * norm.sf(np.abs(z_values))
        return standard_errors[:coefficients.size], z_values, p_values


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    returns_to_scale: str
    censor_limit: float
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
            model = TobitModel(
                returns_to_scale=prepared_run.returns_to_scale,
                censor_limit=prepared_run.censor_limit,
                efficiency_tolerance=prepared_run.efficiency_tolerance,
            )
            result = model.solve(prepared_run.data, prepared_run.column_names)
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
            description="DEA-Tobit：径向 DEA 效率对环境变量的上限截断回归；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python dea_tobit.py --demo\n"
                "  python dea_tobit.py data.xlsx --environment-columns 产业结构\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="第一阶段规模报酬: crs=不变, vrs=可变；"
                                          "缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--censor-limit", type=float, default=None,
                                     help="效率右截断点；缺省用 CENSOR_LIMIT")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        censor_limit = (
            arguments.censor_limit if arguments.censor_limit is not None
            else CENSOR_LIMIT
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            returns_to_scale=returns_to_scale,
            censor_limit=censor_limit,
            efficiency_tolerance=EFFICIENCY_TOLERANCE,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
