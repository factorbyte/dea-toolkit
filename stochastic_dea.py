#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""随机 DEA：对投入产出施加乘性随机扰动，用模拟分布刻画效率。

模型：
  对每个模拟情景 b，给所有 DMU 的每项投入/产出乘以独立的乘性因子
      ξ ~ LogNormal(中位数 1, 对数标准差 SIGMA)
  在扰动后的数据上按投入导向径向 DEA 求效率 θ_b。
  CRS 下 θ 可以大于 1；VRS 端点同理。重复 B 次后汇总每个 DMU：
      - 均值与标准差；
      - 5% / 50% / 95% 分位数；
      - 有效概率 = θ ≥ 1 − 容差 的情景占比。
  固定 RANDOM_SEED 可复现；SIGMA=0 时结果退化为确定性径向效率。

非期望产出按投入方向并入投入块（越少越好），同样参与随机扰动。

结构：
  - 顶部【用户配置区】：数据路径、随机扰动强度、模拟次数与随机种子；
  - dea_core.py          数据读取与校验、报表/CSV 辅助、线性规划求解；
  - StochasticDEAModel   重复模拟求解；
  - StochasticDEAResult  结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python stochastic_dea.py                    # 使用文件顶部配置区
  python stochastic_dea.py --demo             # 内置 4 城市 × 3 年示例
  python stochastic_dea.py --demo --sigma 0.1 --simulations 500 --seed 7
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]

SIGMA = 0.05                 # 乘性扰动的对数标准差；0 表示无随机性
SIMULATIONS = 200            # 模拟次数
RANDOM_SEED = 20260101       # 随机种子；None 表示每次不同
RETURNS_TO_SCALE = "crs"     # "crs" 或 "vrs"
RESULT_FILE = None           # 结果 CSV 输出路径；None 表示不导出
# ==========================================================================

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass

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

PERCENTILES = (5, 50, 95)


@dataclass
class StochasticDEAResult:
    """随机 DEA 的效率分布汇总。"""

    dmu_names: list[str]
    mean_scores: np.ndarray
    std_scores: np.ndarray
    percentiles: np.ndarray
    efficiency_probability: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    sigma: float
    simulations: int
    random_seed: int | None
    returns_to_scale: str

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "mean_score": round_score(self.mean_scores[index]),
                "std_score": round_score(self.std_scores[index]),
                "p05": round_score(self.percentiles[index, 0]),
                "p50": round_score(self.percentiles[index, 1]),
                "p95": round_score(self.percentiles[index, 2]),
                "efficiency_probability": round_score(
                    self.efficiency_probability[index]
                ),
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
            f"模型: 随机 DEA | {returns_to_scale_description} | "
            f"模拟 {self.simulations} 次 | 对数标准差 σ={self.sigma:g} | "
            f"种子 {self.random_seed if self.random_seed is not None else '随机'}"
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
            table_rows.append([
                dmu_name,
                f"{round_score(self.mean_scores[index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.std_scores[index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.percentiles[index, 0]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.percentiles[index, 1]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.percentiles[index, 2]):.{SCORE_DECIMALS}f}",
                f"{self.efficiency_probability[index]:.0%}",
                str(int(self.ranks[index])),
            ])
        report_lines.append(format_table(
            ["DMU", "均值", "标准差", "P5", "P50", "P95", "有效概率", "排名"],
            table_rows,
        ))
        report_lines.append("")
        report_lines.append(
            "说明: 扰动为乘性对数正态（中位数 1）；排名按均值效率，"
            "有效概率为 θ ≥ 1 − 容差 的情景占比"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        return "\n".join(report_lines)


class StochasticDEAModel:
    """随机 DEA 求解器（投入导向径向）。

    参数:
        sigma: 乘性扰动的对数标准差，0 表示无随机性
        simulations: 模拟次数
        random_seed: 随机种子
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定有效性的容差
    """

    def __init__(self, sigma: float = 0.05, simulations: int = 200,
                 random_seed: int | None = None, returns_to_scale: str = "crs",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        if sigma < 0:
            raise ValueError("sigma 不能为负数")
        if simulations < 1:
            raise ValueError("simulations 必须为正整数")
        returns_to_scale = returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        self.sigma = float(sigma)
        self.simulations = int(simulations)
        self.random_seed = None if random_seed is None else int(random_seed)
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> StochasticDEAResult:
        """重复模拟并汇总每个 DMU 的效率分布。"""
        n_undesirable = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable else data.input_matrix
        )
        outputs = data.desirable_output_matrix
        n_inputs, n_dmus = model_inputs.shape
        n_outputs = outputs.shape[0]
        random_generator = np.random.default_rng(self.random_seed)
        simulated_scores = np.empty((self.simulations, n_dmus))
        for simulation_index in range(self.simulations):
            if self.sigma > 0:
                input_factors = random_generator.lognormal(
                    mean=0.0, sigma=self.sigma, size=(n_inputs, n_dmus)
                )
                output_factors = random_generator.lognormal(
                    mean=0.0, sigma=self.sigma, size=(n_outputs, n_dmus)
                )
                scenario_inputs = model_inputs * input_factors
                scenario_outputs = outputs * output_factors
            else:
                scenario_inputs = model_inputs
                scenario_outputs = outputs
            for dmu_index in range(n_dmus):
                simulated_scores[simulation_index, dmu_index] = self._radial(
                    scenario_inputs, scenario_outputs, dmu_index
                )
        mean_scores = simulated_scores.mean(axis=0)
        std_scores = simulated_scores.std(axis=0)
        percentiles = np.percentile(simulated_scores, PERCENTILES, axis=0).T
        efficiency_probability = np.mean(
            simulated_scores >= 1.0 - self.efficiency_tolerance, axis=0
        )
        efficiency_mask = np.asarray(
            mean_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return StochasticDEAResult(
            dmu_names=data.dmu_names,
            mean_scores=mean_scores,
            std_scores=std_scores,
            percentiles=percentiles,
            efficiency_probability=efficiency_probability,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(mean_scores),
            sigma=self.sigma,
            simulations=self.simulations,
            random_seed=self.random_seed,
            returns_to_scale=self.returns_to_scale,
        )

    def _radial(self, inputs: np.ndarray, outputs: np.ndarray,
                dmu_index: int) -> float:
        """求解投入导向径向效率 θ。"""
        n_inputs, n_dmus = inputs.shape
        n_variables = n_dmus + 1
        theta_column = n_dmus
        objective = np.zeros(n_variables)
        objective[theta_column] = 1.0
        n_constraints = n_inputs + outputs.shape[0]
        inequality = np.zeros((n_constraints, n_variables))
        inequality[:n_inputs, :n_dmus] = inputs
        inequality[:n_inputs, theta_column] = -inputs[:, dmu_index]
        inequality[n_inputs:, :n_dmus] = -outputs
        inequality_rhs = np.zeros(n_constraints)
        inequality_rhs[n_inputs:] = -outputs[:, dmu_index]
        equality_matrix, equality_rhs = self._convexity(n_variables, n_dmus)
        solution = solve_linear_program(
            objective,
            inequality_matrix=inequality, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"随机 DEA 求解失败（第 {dmu_index + 1} 个 DMU）",
        )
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
    sigma: float
    simulations: int
    random_seed: int | None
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
            model = StochasticDEAModel(
                sigma=prepared_run.sigma,
                simulations=prepared_run.simulations,
                random_seed=prepared_run.random_seed,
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
            description="随机 DEA：乘性扰动下的效率分布与有效概率；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python stochastic_dea.py --demo --sigma 0.1 --simulations 500\n"
                "  python stochastic_dea.py --demo --rts vrs --seed 7\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--sigma", type=float, default=None,
                                     help="乘性扰动的对数标准差；缺省用 SIGMA")
        argument_parser.add_argument("--simulations", "--sim", type=int, default=None,
                                     help="模拟次数；缺省用 SIMULATIONS")
        argument_parser.add_argument("--seed", type=int, default=None,
                                     help="随机种子；缺省用 RANDOM_SEED")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        sigma = arguments.sigma if arguments.sigma is not None else SIGMA
        simulations = (
            arguments.simulations if arguments.simulations is not None else SIMULATIONS
        )
        random_seed = arguments.seed if arguments.seed is not None else RANDOM_SEED
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            sigma=sigma,
            simulations=simulations,
            random_seed=random_seed,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
