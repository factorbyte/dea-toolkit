#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Malmquist 与 Malmquist-Luenberger 生产率指数脚本。

面板要求：同一实体在每个期别都有观测（平衡面板）；使用期别列与实体列。

标准 Malmquist（Färe et al. 1994，输出导向，CRS/VRS）：
    D_o^s(x,y) = 1/φ，其中 φ = max{φ: X_s λ ≤ x, Y_s λ ≥ φ y}
    M = sqrt[(D^t(x_{t+1})/D^t(x_t)) · (D^{t+1}(x_{t+1})/D^{t+1}(x_t))]
    EC = D^{t+1}(x_{t+1}) / D^t(x_t)
    TC = M / EC
  M > 1 表示生产率提高。

Malmquist-Luenberger（Chung, Färe & Grosskopf 1997）：
    方向 g=(y, -b)，DDF  β = max{β: X_s λ ≤ x, Y_s λ ≥ (1+β)y,
                                   B_s λ ≤ (1-β)b}
    ML = sqrt[((1+β^t_t)/(1+β^t_{t+1})) ·
              ((1+β^{t+1}_{t+1})/(1+β^{t+1}_t))]
    MLECH = (1+β^t_t)/(1+β^{t+1}_{t+1})
    MLTCH = ML / MLECH
  ML > 1 表示环境生产率提高。

结构：
  - 顶部【用户配置区】：数据路径、期别/实体列、指数类型与规模报酬；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - MalmquistModel   面板整理、距离函数与指数计算；
  - MalmquistResult  结果、报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python malmquist_index.py                    # 使用文件顶部配置区
  python malmquist_index.py --demo             # 内置 4 城市 × 3 年示例
  python malmquist_index.py 数据.xlsx --index malmquist --returns-to-scale vrs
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

INDEX_TYPE = "ml"            # "malmquist"=标准 Malmquist，"ml"=Malmquist-Luenberger
FRONTIER_MODE = "adjacent"   # "adjacent"=相邻期前沿，"global"=全局前沿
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
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass
class PanelStructure:
    """平衡面板的期别、实体与按期别分组的矩阵。"""

    entities: list[str]
    periods: list[str]
    input_matrices: list[np.ndarray]
    desirable_output_matrices: list[np.ndarray]
    undesirable_output_matrices: list[np.ndarray]
    global_inputs: np.ndarray
    global_outputs: np.ndarray
    global_bad_outputs: np.ndarray


@dataclass(frozen=True)
class DistanceContext:
    """参考期矩阵与被评价点向量，供距离函数使用。"""

    reference_inputs: np.ndarray
    reference_outputs: np.ndarray
    reference_bad_outputs: np.ndarray
    point_inputs: np.ndarray
    point_outputs: np.ndarray
    point_bad_outputs: np.ndarray


@dataclass
class MalmquistResult:
    """Malmquist / ML 指数结果。"""

    entities: list[str]
    period_from: list[str]
    period_to: list[str]
    malmquist: np.ndarray
    efficiency_change: np.ndarray
    technical_change: np.ndarray
    valid_mask: np.ndarray
    index_type: str
    frontier_mode: str
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个实体-期段展开成一条 CSV 记录。"""
        records = []
        for row_index, entity in enumerate(self.entities):
            records.append({
                "entity": entity,
                "period_from": self.period_from[row_index],
                "period_to": self.period_to[row_index],
                "malmquist": (
                    None if not self.valid_mask[row_index]
                    else round_score(self.malmquist[row_index])
                ),
                "efficiency_change": (
                    None if not self.valid_mask[row_index]
                    else round_score(self.efficiency_change[row_index])
                ),
                "technical_change": (
                    None if not self.valid_mask[row_index]
                    else round_score(self.technical_change[row_index])
                ),
                "valid": int(self.valid_mask[row_index]),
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
        index_title = (
            "Malmquist-Luenberger（ML）" if self.index_type == "ml"
            else "Malmquist"
        )
        frontier_description = (
            "全局前沿" if self.frontier_mode == "global" else "相邻期前沿"
        )
        report_lines = [
            f"模型: {index_title} 生产率指数 | {frontier_description} | "
            f"输出方向 | {returns_to_scale_description}"
        ]
        if source_description:
            report_lines.append(f"数据: {source_description}")
        report_lines.append(
            f"变量: 投入[{'、'.join(column_names.input_columns)}] | "
            f"期望产出[{'、'.join(column_names.desirable_output_columns)}] | "
            f"非期望产出[{'、'.join(column_names.undesirable_output_columns) or '无'}]"
        )
        report_lines.append(
            f"实体数: {len(set(self.entities))} | 指数记录数: {len(self.malmquist)}"
        )
        report_lines.append("")

        table_rows = []
        for row_index, entity in enumerate(self.entities):
            if self.valid_mask[row_index]:
                malmquist_value = round_score(self.malmquist[row_index])
                efficiency_value = round_score(self.efficiency_change[row_index])
                technical_value = round_score(self.technical_change[row_index])
                values = [
                    f"{malmquist_value:.{SCORE_DECIMALS}f}",
                    f"{efficiency_value:.{SCORE_DECIMALS}f}",
                    f"{technical_value:.{SCORE_DECIMALS}f}",
                ]
            else:
                values = ["-", "-", "-"]
            table_rows.append([
                entity,
                f"{self.period_from[row_index]}→{self.period_to[row_index]}",
                *values,
            ])
        report_lines.append(format_table(
            ["实体", "期段", "M/ML", "EC", "TC"], table_rows
        ))
        report_lines.append("")
        valid_malmquist = self.malmquist[self.valid_mask]
        if valid_malmquist.size:
            average_malmquist = round_score(float(np.mean(valid_malmquist)))
            report_lines.append(
                f"平均 M/ML: {average_malmquist:.{SCORE_DECIMALS}f} | "
                f"有效指数 {valid_malmquist.size}/{self.malmquist.size}"
            )
        report_lines.append(
            "说明: M/ML > 1 表示生产率提高；EC 为效率变化，TC 为技术变化；"
            "混合期径向 LP 不可行时留空"
        )
        if self.index_type == "ml":
            report_lines.append("说明: ML 使用方向 g=(y, -b)，同时扩张期望产出、缩减非期望产出")
        else:
            report_lines.append("说明: 标准 Malmquist 不纳入非期望产出")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        return "\n".join(report_lines)


class MalmquistModel:
    """Malmquist / Malmquist-Luenberger 指数求解器。

    参数:
        index_type: "malmquist" 或 "ml"
        returns_to_scale: "crs" 或 "vrs"
        frontier_mode: "adjacent"（相邻期前沿）或 "global"（全局前沿）
        efficiency_tolerance: 数值容差
    """

    def __init__(self, index_type: str = "ml", returns_to_scale: str = "crs",
                 frontier_mode: str = "adjacent",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        index_type = index_type.lower()
        frontier_mode = frontier_mode.lower()
        returns_to_scale = returns_to_scale.lower()
        if index_type not in ("malmquist", "ml"):
            raise ValueError("index_type 只能取 'malmquist' 或 'ml'")
        if frontier_mode not in ("adjacent", "global"):
            raise ValueError("frontier_mode 只能取 'adjacent' 或 'global'")
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.index_type = index_type
        self.frontier_mode = frontier_mode
        self.returns_to_scale = returns_to_scale
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> MalmquistResult:
        """计算所有实体从 t 到 t+1 的相邻期指数。

        处理逻辑：校验平衡面板 → 按期别整理矩阵 → 对每个实体-期段计算四个
        距离函数 → 汇总 M/ML、EC、TC。

        参数:
            data: 含期别/实体元数据的平衡面板 DEAData。

        返回:
            MalmquistResult；不可行的实体-期段在 valid_mask 中标记为 False。

        副作用:
            无；每个实体-期段求解 4 个线性规划。
        """
        panel = self._build_panel(data)
        if len(panel.periods) < 2:
            raise ValueError("Malmquist 至少需要 2 个期别")
        if self.index_type == "ml" and panel.undesirable_output_matrices[0].shape[0] == 0:
            raise ValueError("Malmquist-Luenberger 至少需要 1 个非期望产出列")

        entities, period_from, period_to = [], [], []
        malmquist_values, efficiency_values, technical_values, valid_flags = [], [], [], []
        notes: list[str] = []
        for period_index in range(len(panel.periods) - 1):
            for entity_index, entity in enumerate(panel.entities):
                entities.append(entity)
                period_from.append(panel.periods[period_index])
                period_to.append(panel.periods[period_index + 1])
                if self.index_type == "ml":
                    values = self._ml_index(panel, period_index, entity_index)
                else:
                    values = self._malmquist_index(panel, period_index, entity_index)
                if values is None:
                    malmquist_values.append(np.nan)
                    efficiency_values.append(np.nan)
                    technical_values.append(np.nan)
                    valid_flags.append(False)
                    notes.append(
                        f"{entity} {period_from[-1]}→{period_to[-1]} 的距离函数不可行"
                    )
                else:
                    malmquist_values.append(values[0])
                    efficiency_values.append(values[1])
                    technical_values.append(values[2])
                    valid_flags.append(True)

        return MalmquistResult(
            entities=entities,
            period_from=period_from,
            period_to=period_to,
            malmquist=np.asarray(malmquist_values, dtype=float),
            efficiency_change=np.asarray(efficiency_values, dtype=float),
            technical_change=np.asarray(technical_values, dtype=float),
            valid_mask=np.asarray(valid_flags, dtype=bool),
            index_type=self.index_type,
            frontier_mode=self.frontier_mode,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _build_panel(self, data: DEAData) -> PanelStructure:
        """校验平衡面板并按期别整理矩阵。"""
        periods = sorted(set(data.periods))
        entities = sorted(set(data.entities))
        if not periods or not entities or any(not value for value in periods + entities):
            raise ValueError("Malmquist 需要非空的期别列与实体列")
        if len(entities) < 2:
            raise ValueError("Malmquist 至少需要 2 个实体")

        row_lookup: dict[tuple[str, str], int] = {}
        for row_index, (period, entity) in enumerate(zip(data.periods, data.entities)):
            key = (period, entity)
            if key in row_lookup:
                raise ValueError(f"实体 '{entity}' 在期别 '{period}' 存在重复观测")
            row_lookup[key] = row_index
        expected_keys = {(period, entity) for period in periods for entity in entities}
        missing_keys = expected_keys - set(row_lookup)
        if missing_keys:
            preview = sorted(missing_keys)[:5]
            raise ValueError(f"面板不平衡，缺少实体-期别观测: {preview}")

        input_matrices, desirable_matrices, undesirable_matrices = [], [], []
        for period in periods:
            indices = [row_lookup[(period, entity)] for entity in entities]
            input_matrices.append(data.input_matrix[:, indices])
            desirable_matrices.append(data.desirable_output_matrix[:, indices])
            undesirable_matrices.append(data.undesirable_output_matrix[:, indices])
        return PanelStructure(
            entities=entities,
            periods=periods,
            input_matrices=input_matrices,
            desirable_output_matrices=desirable_matrices,
            undesirable_output_matrices=undesirable_matrices,
            global_inputs=np.hstack(input_matrices),
            global_outputs=np.hstack(desirable_matrices),
            global_bad_outputs=np.hstack(undesirable_matrices),
        )

    def _malmquist_index(self, panel: PanelStructure, period_index: int,
                         entity_index: int) -> tuple[float, float, float] | None:
        """计算标准 Malmquist 的 M、EC、TC。"""
        t0 = period_index
        t1 = period_index + 1
        d_tt = self._output_distance(
            self._distance_context(panel, t0, t0, entity_index)
        )
        d_t1t1 = self._output_distance(
            self._distance_context(panel, t1, t1, entity_index)
        )
        if self.frontier_mode == "global":
            d_g_t = self._output_distance(
                self._global_context(panel, t0, entity_index)
            )
            d_g_t1 = self._output_distance(
                self._global_context(panel, t1, entity_index)
            )
            distances = [d_tt, d_t1t1, d_g_t, d_g_t1]
            if any(value is None or value <= 0 for value in distances):
                return None
            malmquist = float(d_g_t1 / d_g_t)
        else:
            d_tt1 = self._output_distance(
                self._distance_context(panel, t0, t1, entity_index)
            )
            d_t1t = self._output_distance(
                self._distance_context(panel, t1, t0, entity_index)
            )
            distances = [d_tt, d_t1t1, d_tt1, d_t1t]
            if any(value is None or value <= 0 for value in distances):
                return None
            malmquist = float(np.sqrt((d_tt1 / d_tt) * (d_t1t1 / d_t1t)))
        efficiency_change = float(d_t1t1 / d_tt)
        technical_change = float(malmquist / efficiency_change) if efficiency_change > 0 else np.nan
        return malmquist, efficiency_change, technical_change

    def _ml_index(self, panel: PanelStructure, period_index: int,
                 entity_index: int) -> tuple[float, float, float] | None:
        """计算 Malmquist-Luenberger 的 ML、MLECH、MLTCH。"""
        t0 = period_index
        t1 = period_index + 1
        dtt = self._directional_distance(
            self._distance_context(panel, t0, t0, entity_index)
        )
        dt1t1 = self._directional_distance(
            self._distance_context(panel, t1, t1, entity_index)
        )
        if self.frontier_mode == "global":
            d_g_t = self._directional_distance(
                self._global_context(panel, t0, entity_index)
            )
            d_g_t1 = self._directional_distance(
                self._global_context(panel, t1, entity_index)
            )
            distances = [dtt, dt1t1, d_g_t, d_g_t1]
            if any(value is None for value in distances):
                return None
            malmquist = float((1.0 + d_g_t) / (1.0 + d_g_t1))
        else:
            dtt1 = self._directional_distance(
                self._distance_context(panel, t0, t1, entity_index)
            )
            dt1t = self._directional_distance(
                self._distance_context(panel, t1, t0, entity_index)
            )
            distances = [dtt, dt1t1, dtt1, dt1t]
            if any(value is None for value in distances):
                return None
            malmquist = float(np.sqrt(
                ((1.0 + dtt) / (1.0 + dtt1)) * ((1.0 + dt1t1) / (1.0 + dt1t))
            ))
        efficiency_change = float((1.0 + dtt) / (1.0 + dt1t1))
        technical_change = float(malmquist / efficiency_change) if efficiency_change > 0 else np.nan
        return malmquist, efficiency_change, technical_change

    def _distance_context(self, panel: PanelStructure, reference_period: int,
                          point_period: int, entity_index: int) -> DistanceContext:
        """构造参考期矩阵与被评价点向量。"""
        return DistanceContext(
            reference_inputs=panel.input_matrices[reference_period],
            reference_outputs=panel.desirable_output_matrices[reference_period],
            reference_bad_outputs=panel.undesirable_output_matrices[reference_period],
            point_inputs=panel.input_matrices[point_period][:, entity_index],
            point_outputs=panel.desirable_output_matrices[point_period][:, entity_index],
            point_bad_outputs=panel.undesirable_output_matrices[point_period][:, entity_index],
        )

    def _global_context(self, panel: PanelStructure, point_period: int,
                        entity_index: int) -> DistanceContext:
        """构造全局参考集与被评价点向量。"""
        return DistanceContext(
            reference_inputs=panel.global_inputs,
            reference_outputs=panel.global_outputs,
            reference_bad_outputs=panel.global_bad_outputs,
            point_inputs=panel.input_matrices[point_period][:, entity_index],
            point_outputs=panel.desirable_output_matrices[point_period][:, entity_index],
            point_bad_outputs=panel.undesirable_output_matrices[point_period][:, entity_index],
        )

    def _output_distance(self, context: DistanceContext) -> float | None:
        """构造输出距离函数 D_o = 1/φ。"""
        reference_inputs = context.reference_inputs
        reference_outputs = context.reference_outputs
        x = context.point_inputs
        y = context.point_outputs
        n_inputs = reference_inputs.shape[0]
        n_outputs = reference_outputs.shape[0]
        n_reference_dmus = reference_inputs.shape[1]
        n_variables = n_reference_dmus + 1
        phi_column = n_reference_dmus
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[phi_column] = -1.0

        n_constraints = n_inputs + n_outputs
        inequality_matrix = np.zeros((n_constraints, n_variables))
        inequality_rhs = np.zeros(n_constraints)
        inequality_matrix[:n_inputs, :n_reference_dmus] = reference_inputs
        inequality_rhs[:n_inputs] = x
        output_rows = slice(n_inputs, n_inputs + n_outputs)
        inequality_matrix[output_rows, :n_reference_dmus] = -reference_outputs
        inequality_matrix[output_rows, phi_column] = y
        inequality_rhs[output_rows] = 0.0

        equality_matrix, equality_rhs = self._convexity_constraint(n_variables, n_reference_dmus)
        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context="Malmquist 输出距离函数求解失败",
            require_success=False,
        )
        if not solution.success:
            return None
        phi = float(solution.x[phi_column])
        if phi <= MIN_SCALING_FACTOR:
            return None
        return 1.0 / phi

    def _directional_distance(self, context: DistanceContext) -> float | None:
        """构造方向 g=(y,-b) 的 DDF β。"""
        reference_inputs = context.reference_inputs
        reference_outputs = context.reference_outputs
        reference_bad_outputs = context.reference_bad_outputs
        x = context.point_inputs
        y = context.point_outputs
        b = context.point_bad_outputs
        n_inputs = reference_inputs.shape[0]
        n_outputs = reference_outputs.shape[0]
        n_bad_outputs = reference_bad_outputs.shape[0]
        n_reference_dmus = reference_inputs.shape[1]
        n_variables = n_reference_dmus + 1
        beta_column = n_reference_dmus
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[beta_column] = -1.0
        variable_bounds = (
            [(0.0, None)] * n_reference_dmus + [(-1.0 + 1e-9, None)]
        )

        n_constraints = n_inputs + n_outputs + n_bad_outputs
        inequality_matrix = np.zeros((n_constraints, n_variables))
        inequality_rhs = np.zeros(n_constraints)
        inequality_matrix[:n_inputs, :n_reference_dmus] = reference_inputs
        inequality_rhs[:n_inputs] = x

        good_rows = slice(n_inputs, n_inputs + n_outputs)
        inequality_matrix[good_rows, :n_reference_dmus] = -reference_outputs
        inequality_matrix[good_rows, beta_column] = y
        inequality_rhs[good_rows] = -y

        bad_rows = slice(n_inputs + n_outputs, n_constraints)
        inequality_matrix[bad_rows, :n_reference_dmus] = reference_bad_outputs
        inequality_matrix[bad_rows, beta_column] = b
        inequality_rhs[bad_rows] = b

        equality_matrix, equality_rhs = self._convexity_constraint(n_variables, n_reference_dmus)
        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            variable_bounds=variable_bounds,
            error_context="Malmquist-Luenberger 方向距离函数求解失败",
            require_success=False,
        )
        if not solution.success:
            return None
        return float(solution.x[beta_column])

    def _convexity_constraint(self, n_variables: int, n_reference_dmus: int
                              ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """构造 VRS 凸性约束。"""
        if self.returns_to_scale == "crs":
            return None, None
        equality_matrix = np.zeros((1, n_variables))
        equality_matrix[0, :n_reference_dmus] = 1.0
        return equality_matrix, np.array([1.0])


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    index_type: str
    frontier_mode: str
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
            model = MalmquistModel(
                index_type=prepared_run.index_type,
                returns_to_scale=prepared_run.returns_to_scale,
                frontier_mode=prepared_run.frontier_mode,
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
            description="Malmquist / Malmquist-Luenberger 生产率指数；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python malmquist_index.py --demo\n"
                "  python malmquist_index.py --demo --index malmquist\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--index", choices=("malmquist", "ml"), default=None,
                                     help="指数类型: malmquist 或 ml；缺省用 INDEX_TYPE")
        argument_parser.add_argument("--frontier", choices=("adjacent", "global"),
                                     default=None,
                                     help="前沿口径: adjacent=相邻期, global=全局；"
                                          "缺省用 FRONTIER_MODE")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"数值容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        index_type = arguments.index if arguments.index is not None else INDEX_TYPE
        frontier_mode = (
            arguments.frontier if arguments.frontier is not None else FRONTIER_MODE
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
            index_type=index_type,
            frontier_mode=frontier_mode,
            returns_to_scale=returns_to_scale,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
