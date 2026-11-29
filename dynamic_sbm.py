#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tone-Tsutsui（2010）动态 SBM 脚本。

面板要求：同一实体在每个期别都有观测（平衡面板）；使用期别列与实体列。
结转变量分为好结转（越多越好）和坏结转（越少越好）；当前期非期望产出
按投入方向并入投入块。

模型（非导向动态 SBM）：
    ρ = [1/T Σ_t (1 - 1/(m+n_bad))·(Σ s⁻_it/x_iot + Σ s^bad_ct/z^bad_cot)]
        /
        [1/T Σ_t (1 + 1/(s+n_good))·(Σ s⁺_rt/y_rot + Σ s^good_ct/z^good_cot)]
    s.t. X_t λ_t + s⁻_t = x_ot
         Y_t λ_t - s⁺_t = y_ot
         G_t λ_t - s^good_t = g_ot
         B_t λ_t + s^bad_t = b_ot
         G_t λ_t = G_t λ_{t+1},  B_t λ_t = B_t λ_{t+1}（结转连续性）
         Σλ_t = 1（VRS）
    λ, s ≥ 0
经 Charnes-Cooper 变换后求解；同时输出综合得分与各期得分。

结构：
  - 顶部【用户配置区】：数据路径、期别/实体列、好/坏结转列；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - DynamicSBMModel  动态 SBM 求解；
  - DynamicSBMResult 结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python dynamic_sbm.py                    # 使用文件顶部配置区
  python dynamic_sbm.py --demo             # 内置 4 城市 × 3 年示例
  python dynamic_sbm.py 数据.xlsx --good-carry-over-columns 资本存量 --returns-to-scale vrs
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

# =============================== 用户配置区 ===============================
DATA_FILE = "sample_data.csv"
EXCEL_SHEET = 0

DMU_COLUMNS = ["城市代码", "年份"]
PERIOD_COLUMN = "年份"
ENTITY_COLUMNS = ["城市代码"]
INPUT_COLUMNS = ["资本投入", "劳动投入"]
DESIRABLE_OUTPUT_COLUMNS = ["GDP", "财政收入"]
UNDESIRABLE_OUTPUT_COLUMNS = ["工业废水排放量"]
GOOD_CARRY_OVER_COLUMNS = ["资本存量"]
BAD_CARRY_OVER_COLUMNS = []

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
        period_column=PERIOD_COLUMN,
        entity_columns=tuple(ENTITY_COLUMNS),
        good_carry_over_columns=tuple(GOOD_CARRY_OVER_COLUMNS),
        bad_carry_over_columns=tuple(BAD_CARRY_OVER_COLUMNS),
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class DynamicPanel:
    """按期别整理的动态面板矩阵。"""

    entities: list[str]
    periods: list[str]
    input_matrices: list[np.ndarray]
    desirable_output_matrices: list[np.ndarray]
    good_carry_over_matrices: list[np.ndarray]
    bad_carry_over_matrices: list[np.ndarray]


@dataclass
class DynamicSBMResult:
    """动态 SBM 结果。"""

    entities: list[str]
    periods: list[str]
    overall_scores: np.ndarray
    period_scores: np.ndarray
    efficiency_mask: np.ndarray
    ranks: np.ndarray
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个实体展开成一条 CSV 记录。"""
        records = []
        for entity_index, entity in enumerate(self.entities):
            record: dict[str, object] = {
                "entity": entity,
                "overall_score": round_score(self.overall_scores[entity_index]),
                "efficient": int(self.efficiency_mask[entity_index]),
                "rank": int(self.ranks[entity_index]),
            }
            for period_index, period in enumerate(self.periods):
                record[f"period_score_{period}"] = round_score(
                    self.period_scores[entity_index, period_index]
                )
            records.append(record)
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
            f"模型: Tone-Tsutsui 动态 SBM | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{'、'.join(column_names.undesirable_output_columns) or '无'}] | "
            f"好结转[{'、'.join(column_names.good_carry_over_columns) or '无'}] | "
            f"坏结转[{'、'.join(column_names.bad_carry_over_columns) or '无'}]"
        )
        report_lines.append(
            f"实体数: {len(self.entities)} | 期别数: {len(self.periods)}"
        )
        report_lines.append("")

        table_header = ["实体", "综合得分", *self.periods, "排名"]
        table_rows = []
        for entity_index, entity in enumerate(self.entities):
            row = [
                entity,
                f"{round_score(self.overall_scores[entity_index]):.{SCORE_DECIMALS}f}",
            ]
            for period_index in range(len(self.periods)):
                period_score = round_score(
                    self.period_scores[entity_index, period_index]
                )
                row.append(f"{period_score:.{SCORE_DECIMALS}f}")
            row.append(str(int(self.ranks[entity_index])))
            table_rows.append(row)
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_names = [self.entities[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"综合有效实体共 {len(efficient_names)} 个: "
            f"{'、'.join(efficient_names) if efficient_names else '无'}"
        )
        report_lines.append(
            "说明: 综合得分由各期投入/期望产出/结转松弛汇总得到；"
            "期别得分取最优解下各期单独效率"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 当前期非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class DynamicSBMModel:
    """Tone-Tsutsui 非导向动态 SBM 求解器。

    参数:
        returns_to_scale: "crs" 或 "vrs"
        efficiency_tolerance: 判定综合有效性的容差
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

    def solve(self, data: DEAData) -> DynamicSBMResult:
        """求解所有实体的动态 SBM。

        处理逻辑：校验平衡面板 → 按期别整理投入/产出/结转矩阵 → 每个实体
        求解一个跨期 LP → 计算综合得分与期别得分。

        参数:
            data: 含期别/实体/结转元数据的平衡面板 DEAData。

        返回:
            DynamicSBMResult。

        副作用:
            无；每个实体求解一个线性规划。
        """
        panel = self._build_panel(data)
        if len(panel.periods) < 2:
            raise ValueError("动态 SBM 至少需要 2 个期别")
        if len(panel.entities) < 2:
            raise ValueError("动态 SBM 至少需要 2 个实体")

        overall_scores = np.empty(len(panel.entities))
        period_scores = np.empty((len(panel.entities), len(panel.periods)))
        notes: list[str] = []
        for entity_index in range(len(panel.entities)):
            overall, per_period = self._solve_entity(panel, entity_index)
            overall_scores[entity_index] = overall
            period_scores[entity_index] = per_period

        efficiency_mask = np.asarray(
            overall_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        return DynamicSBMResult(
            entities=panel.entities,
            periods=panel.periods,
            overall_scores=overall_scores,
            period_scores=period_scores,
            efficiency_mask=efficiency_mask,
            ranks=assign_ranks_with_ties(overall_scores),
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _build_panel(self, data: DEAData) -> DynamicPanel:
        """校验平衡面板并整理各期矩阵。"""
        periods = sorted(set(data.periods))
        entities = sorted(set(data.entities))
        if not periods or not entities or any(not value for value in periods + entities):
            raise ValueError("动态 SBM 需要非空的期别列与实体列")
        if (data.good_carry_over_matrix.size
                and (data.good_carry_over_matrix <= 0).any()):
            raise ValueError("动态 SBM 要求好结转变量为正数")
        if (data.bad_carry_over_matrix.size
                and (data.bad_carry_over_matrix <= 0).any()):
            raise ValueError("动态 SBM 要求坏结转变量为正数")

        row_lookup: dict[tuple[str, str], int] = {}
        for row_index, (period, entity) in enumerate(zip(data.periods, data.entities)):
            key = (period, entity)
            if key in row_lookup:
                raise ValueError(f"实体 '{entity}' 在期别 '{period}' 存在重复观测")
            row_lookup[key] = row_index
        expected = {(period, entity) for period in periods for entity in entities}
        missing = expected - set(row_lookup)
        if missing:
            raise ValueError(f"面板不平衡，缺少实体-期别观测: {sorted(missing)[:5]}")

        input_matrices, desirable_matrices = [], []
        good_matrices, bad_matrices = [], []
        for period in periods:
            indices = [row_lookup[(period, entity)] for entity in entities]
            current_inputs = data.input_matrix[:, indices]
            if data.undesirable_output_matrix.shape[0]:
                current_inputs = np.vstack([
                    current_inputs, data.undesirable_output_matrix[:, indices]
                ])
            input_matrices.append(current_inputs)
            desirable_matrices.append(data.desirable_output_matrix[:, indices])
            good_matrices.append(data.good_carry_over_matrix[:, indices])
            bad_matrices.append(data.bad_carry_over_matrix[:, indices])
        return DynamicPanel(
            entities=entities,
            periods=periods,
            input_matrices=input_matrices,
            desirable_output_matrices=desirable_matrices,
            good_carry_over_matrices=good_matrices,
            bad_carry_over_matrices=bad_matrices,
        )

    def _solve_entity(self, panel: DynamicPanel, entity_index: int
                      ) -> tuple[float, np.ndarray]:
        """求解单个实体跨所有期别的动态 SBM。"""
        n_entities = len(panel.entities)
        n_periods = len(panel.periods)
        n_inputs = panel.input_matrices[0].shape[0]
        n_outputs = panel.desirable_output_matrices[0].shape[0]
        n_good = panel.good_carry_over_matrices[0].shape[0]
        n_bad = panel.bad_carry_over_matrices[0].shape[0]
        block_size = n_entities + n_inputs + n_outputs + n_good + n_bad
        tau_column = block_size * n_periods
        n_variables = tau_column + 1

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[tau_column] = 1.0
        period_norm_inputs = n_periods * (n_inputs + n_bad)
        period_norm_outputs = n_periods * (n_outputs + n_good)

        equalities: list[np.ndarray] = []
        rhs: list[float] = []

        for period_index in range(n_periods):
            start = period_index * block_size
            lambda_start = start
            slack_input_start = lambda_start + n_entities
            slack_good_output_start = slack_input_start + n_inputs
            slack_good_carry_start = slack_good_output_start + n_outputs
            slack_bad_carry_start = slack_good_carry_start + n_good
            lambda_end = lambda_start + n_entities

            x_o = panel.input_matrices[period_index][:, entity_index]
            y_o = panel.desirable_output_matrices[period_index][:, entity_index]
            g_o = panel.good_carry_over_matrices[period_index][:, entity_index]
            b_o = panel.bad_carry_over_matrices[period_index][:, entity_index]

            objective_coefficients[slack_input_start:slack_input_start + n_inputs] = (
                -1.0 / (period_norm_inputs * x_o)
            )
            if n_bad:
                objective_coefficients[
                    slack_bad_carry_start:slack_bad_carry_start + n_bad
                ] = -1.0 / (period_norm_inputs * b_o)

            for input_index in range(n_inputs):
                row = np.zeros(n_variables)
                row[lambda_start:lambda_end] = panel.input_matrices[period_index][input_index]
                row[slack_input_start + input_index] = 1.0
                row[tau_column] = -x_o[input_index]
                equalities.append(row)
                rhs.append(0.0)

            for output_index in range(n_outputs):
                row = np.zeros(n_variables)
                row[lambda_start:lambda_end] = (
                    panel.desirable_output_matrices[period_index][output_index]
                )
                row[slack_good_output_start + output_index] = -1.0
                row[tau_column] = -y_o[output_index]
                equalities.append(row)
                rhs.append(0.0)

            for carry_index in range(n_good):
                row = np.zeros(n_variables)
                row[lambda_start:lambda_end] = (
                    panel.good_carry_over_matrices[period_index][carry_index]
                )
                row[slack_good_carry_start + carry_index] = -1.0
                row[tau_column] = -g_o[carry_index]
                equalities.append(row)
                rhs.append(0.0)

            for carry_index in range(n_bad):
                row = np.zeros(n_variables)
                row[lambda_start:lambda_end] = (
                    panel.bad_carry_over_matrices[period_index][carry_index]
                )
                row[slack_bad_carry_start + carry_index] = 1.0
                row[tau_column] = -b_o[carry_index]
                equalities.append(row)
                rhs.append(0.0)

            if self.returns_to_scale == "vrs":
                row = np.zeros(n_variables)
                row[lambda_start:lambda_end] = 1.0
                row[tau_column] = -1.0
                equalities.append(row)
                rhs.append(0.0)

        normalization = np.zeros(n_variables)
        normalization[tau_column] = 1.0
        for period_index in range(n_periods):
            start = period_index * block_size
            slack_good_output_start = start + n_entities + n_inputs
            slack_good_carry_start = slack_good_output_start + n_outputs
            y_o = panel.desirable_output_matrices[period_index][:, entity_index]
            g_o = panel.good_carry_over_matrices[period_index][:, entity_index]
            normalization[
                slack_good_output_start:slack_good_output_start + n_outputs
            ] = 1.0 / (period_norm_outputs * y_o)
            if n_good:
                normalization[
                    slack_good_carry_start:slack_good_carry_start + n_good
                ] = 1.0 / (period_norm_outputs * g_o)
        equalities.append(normalization)
        rhs.append(1.0)

        for period_index in range(n_periods - 1):
            current_start = period_index * block_size
            next_start = (period_index + 1) * block_size
            for carry_index in range(n_good):
                row = np.zeros(n_variables)
                row[current_start:current_start + n_entities] = (
                    panel.good_carry_over_matrices[period_index][carry_index]
                )
                row[next_start:next_start + n_entities] = -(
                    panel.good_carry_over_matrices[period_index][carry_index]
                )
                equalities.append(row)
                rhs.append(0.0)
            for carry_index in range(n_bad):
                row = np.zeros(n_variables)
                row[current_start:current_start + n_entities] = (
                    panel.bad_carry_over_matrices[period_index][carry_index]
                )
                row[next_start:next_start + n_entities] = -(
                    panel.bad_carry_over_matrices[period_index][carry_index]
                )
                equalities.append(row)
                rhs.append(0.0)

        solution = solve_linear_program(
            objective_coefficients,
            equality_matrix=np.asarray(equalities), equality_rhs=np.asarray(rhs),
            error_context=f"动态 SBM 求解失败（实体 {panel.entities[entity_index]}）",
        )
        tau = float(solution.x[tau_column])
        if tau <= MIN_SCALING_FACTOR:
            raise RuntimeError(f"动态 SBM 缩放因子非正（实体 {panel.entities[entity_index]}）")
        overall = float(solution.fun)
        period_scores = np.empty(n_periods)
        for period_index in range(n_periods):
            start = period_index * block_size
            lambda_start = start
            slack_input_start = start + n_entities
            slack_good_output_start = slack_input_start + n_inputs
            slack_good_carry_start = slack_good_output_start + n_outputs
            slack_bad_carry_start = slack_good_carry_start + n_good
            x_o = panel.input_matrices[period_index][:, entity_index]
            y_o = panel.desirable_output_matrices[period_index][:, entity_index]
            g_o = panel.good_carry_over_matrices[period_index][:, entity_index]
            b_o = panel.bad_carry_over_matrices[period_index][:, entity_index]
            input_slacks = solution.x[
                slack_input_start:slack_input_start + n_inputs
            ] / tau
            good_output_slacks = solution.x[
                slack_good_output_start:slack_good_output_start + n_outputs
            ] / tau
            good_carry_slacks = solution.x[
                slack_good_carry_start:slack_good_carry_start + n_good
            ] / tau if n_good else np.zeros(0)
            bad_carry_slacks = solution.x[
                slack_bad_carry_start:slack_bad_carry_start + n_bad
            ] / tau if n_bad else np.zeros(0)
            input_inefficiency = (
                np.sum(input_slacks / x_o) / (n_inputs + n_bad)
                + (np.sum(bad_carry_slacks / b_o) / (n_inputs + n_bad) if n_bad else 0.0)
            )
            output_inefficiency = (
                np.sum(good_output_slacks / y_o) / (n_outputs + n_good)
                + (np.sum(good_carry_slacks / g_o) / (n_outputs + n_good) if n_good else 0.0)
            )
            period_scores[period_index] = (
                (1.0 - input_inefficiency) / (1.0 + output_inefficiency)
            )
        return overall, period_scores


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
            model = DynamicSBMModel(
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
            description="Tone-Tsutsui 动态 SBM（好/坏结转）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python dynamic_sbm.py --demo\n"
                "  python dynamic_sbm.py --demo --returns-to-scale vrs\n"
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
