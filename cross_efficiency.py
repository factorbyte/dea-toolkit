#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交叉效率（Cross-Efficiency）DEA 脚本。

模型（Sexton et al. 1986；Doyle & Green 1994 二级目标）：
  1. 对每个 DMU d，用 CCR 乘数型模型求其自评效率
        max Σ_r u_r y_rd
        s.t. Σ_i v_i x_id = 1
             Σ_r u_r y_rj - Σ_i v_i x_ij ≤ 0  （所有 DMU）
             u_r, v_i ≥ 0
  2. 固定自评效率后，用 Doyle-Green 二级目标选取唯一权重：
        aggressive：min Σ_r u_r (Σ_{j≠d} y_rj)
        benevolent：max Σ_r u_r (Σ_{j≠d} y_rj)
        s.t. Σ_i v_i (Σ_{j≠d} x_ij) = 1
             Σ_r u_r y_rd - E_dd·Σ_i v_i x_id = 0
             Σ_r u_r y_rj - Σ_i v_i x_ij ≤ 0  （j≠d）
             u_r, v_i ≥ 0
  3. 交叉效率 E_{d,k} = (Σ_r u_r^d y_rk) / (Σ_i v_i^d x_ik)；
     交叉效率均值对每一列 k 在所有评价者（含自评）上取平均。

非期望产出按“投入方向”并入投入块（越少越好）。CCR 为 CRS 乘数型。

结构：
  - 顶部【用户配置区】：数据路径、二级目标与指标变量；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - CrossEfficiencyModel  交叉效率求解；
  - CrossEfficiencyResult 结果、控制台报表与 CSV/矩阵导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python cross_efficiency.py                    # 使用文件顶部配置区
  python cross_efficiency.py --demo             # 内置 4 城市 × 3 年示例
  python cross_efficiency.py 数据.xlsx --objective benevolent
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
SECONDARY_OBJECTIVE = "aggressive"  # "aggressive"=进取型，"benevolent"=仁慈型
RESULT_FILE = None                  # 交叉效率均值 CSV；None 表示不导出
MATRIX_FILE = None                  # 完整交叉效率矩阵 CSV（长表）；None 表示不导出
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
class CrossEfficiencyResult:
    """一次交叉效率求解的结果，含报表与 CSV/矩阵导出。"""

    dmu_names: list[str]
    self_efficiencies: np.ndarray            # 自评效率（CCR）
    cross_efficiency_matrix: np.ndarray      # (n, n)，行=评价者，列=被评价 DMU
    average_cross_efficiencies: np.ndarray   # 每列均值（含自评）
    efficiency_mask: np.ndarray              # 自评效率 = 1
    ranks: np.ndarray                        # 按交叉效率均值排名
    secondary_objective: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条交叉效率均值记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "self_efficiency": round_score(self.self_efficiencies[dmu_index]),
                "average_cross_efficiency": round_score(
                    self.average_cross_efficiencies[dmu_index]
                ),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            })
        return records

    def write_csv(self, path: str) -> None:
        """写出交叉效率均值 CSV。"""
        write_csv_records(path, self.to_records())

    def write_matrix_csv(self, path: str) -> None:
        """写出完整交叉效率矩阵（长表：评价者、被评价 DMU、效率值）。"""
        records = []
        for evaluator_index, evaluator_name in enumerate(self.dmu_names):
            for evaluated_index, evaluated_name in enumerate(self.dmu_names):
                records.append({
                    "evaluator": evaluator_name,
                    "evaluated": evaluated_name,
                    "cross_efficiency": round_score(
                        self.cross_efficiency_matrix[evaluator_index, evaluated_index]
                    ),
                })
        write_csv_records(path, records)

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。"""
        objective_description = (
            "进取型（aggressive）" if self.secondary_objective == "aggressive"
            else "仁慈型（benevolent）"
        )
        report_lines = [
            f"模型: 交叉效率 DEA（CCR 乘数型） | 二级目标: {objective_description}"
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

        table_header = ["DMU", "自评效率", "交叉效率均值", "排名"]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            self_efficiency = round_score(self.self_efficiencies[dmu_index])
            average_cross_efficiency = round_score(
                self.average_cross_efficiencies[dmu_index]
            )
            table_rows.append([
                dmu_name,
                f"{self_efficiency:.{SCORE_DECIMALS}f}",
                f"{average_cross_efficiency:.{SCORE_DECIMALS}f}",
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"自评有效 DMU（CCR = 1）共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        report_lines.append(
            "说明: 交叉效率均值对每一列在所有评价者（含自评）上取平均；"
            "二级目标用于在自评效率相同时确定唯一权重"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        average_self_efficiency = round_score(float(np.mean(self.self_efficiencies)))
        average_cross_efficiency = round_score(
            float(np.mean(self.average_cross_efficiencies))
        )
        report_lines.append(
            f"平均自评效率: {average_self_efficiency:.{SCORE_DECIMALS}f}"
        )
        report_lines.append(
            f"平均交叉效率: {average_cross_efficiency:.{SCORE_DECIMALS}f}"
        )
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


class CrossEfficiencyModel:
    """交叉效率 DEA 求解器（CCR 乘数型 + Doyle-Green 二级目标）。

    参数:
        secondary_objective: "aggressive" 或 "benevolent"
        efficiency_tolerance: 判定自评有效的容差
    """

    def __init__(self, secondary_objective: str = "aggressive",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        secondary_objective = secondary_objective.lower()
        if secondary_objective not in ("aggressive", "benevolent"):
            raise ValueError("secondary_objective 只能取 'aggressive' 或 'benevolent'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.secondary_objective = secondary_objective
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> CrossEfficiencyResult:
        """求解所有 DMU 的自评效率与交叉效率矩阵。

        处理逻辑：逐个 DMU 求 CCR 自评效率 → 解 Doyle-Green 二级目标得到权重 →
        计算交叉效率矩阵与每列均值。

        参数:
            data: 已完成 IO 校验的 DEAData。

        返回:
            CrossEfficiencyResult，包含自评效率、矩阵、均值、排名与提示。

        副作用:
            无；每个 DMU 需要求解 2 个线性规划。
        """
        n_dmus = data.input_matrix.shape[1]
        if n_dmus < 2:
            raise ValueError("交叉效率至少需要 2 个 DMU")
        n_undesirable_outputs = data.undesirable_output_matrix.shape[0]
        model_inputs = (
            np.vstack([data.input_matrix, data.undesirable_output_matrix])
            if n_undesirable_outputs else data.input_matrix
        )
        desirable_outputs = data.desirable_output_matrix

        self_efficiencies = np.empty(n_dmus)
        cross_efficiency_matrix = np.empty((n_dmus, n_dmus))
        for dmu_index in range(n_dmus):
            self_efficiency = self._solve_self_efficiency(
                model_inputs, desirable_outputs, dmu_index
            )
            self_efficiencies[dmu_index] = self_efficiency
            input_weights, output_weights = self._solve_secondary_objective(
                model_inputs, desirable_outputs, dmu_index, self_efficiency
            )
            for evaluated_index in range(n_dmus):
                denominator = float(model_inputs[:, evaluated_index] @ input_weights)
                assert denominator > 0, (
                    f"交叉效率分母非正：评价者 {data.dmu_names[dmu_index]}，"
                    f"被评价 {data.dmu_names[evaluated_index]}"
                )
                cross_efficiency_matrix[dmu_index, evaluated_index] = float(
                    desirable_outputs[:, evaluated_index] @ output_weights
                ) / denominator

        # 二级目标已固定自评效率；用原值覆盖对角线以消除数值误差
        np.fill_diagonal(cross_efficiency_matrix, self_efficiencies)
        average_cross_efficiencies = np.mean(cross_efficiency_matrix, axis=0)
        efficiency_mask = np.asarray(
            self_efficiencies >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        ranks = assign_ranks_with_ties(average_cross_efficiencies)
        notes: list[str] = []
        if np.any(cross_efficiency_matrix > 1.0 + self.efficiency_tolerance):
            notes.append("部分交叉效率超过 1，可能存在数值误差，请检查数据与求解结果")

        return CrossEfficiencyResult(
            dmu_names=data.dmu_names,
            self_efficiencies=self_efficiencies,
            cross_efficiency_matrix=cross_efficiency_matrix,
            average_cross_efficiencies=average_cross_efficiencies,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            secondary_objective=self.secondary_objective,
            notes=notes,
        )

    def _solve_self_efficiency(self, model_inputs: np.ndarray,
                               desirable_outputs: np.ndarray,
                               dmu_index: int) -> float:
        """求解第 dmu_index 个 DMU 的 CCR 自评效率（乘数型）。

            max Σ_r u_r y_rd
            s.t. Σ_i v_i x_id = 1
                 Σ_r u_r y_rj - Σ_i v_i x_ij ≤ 0（所有 DMU）
                 u, v ≥ 0

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）。
            desirable_outputs: (s, n) 期望产出。
            dmu_index: 被评价 DMU 的列下标。

        返回:
            CCR 自评效率（≤ 1）。

        副作用:
            无；求解一个线性规划。
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        n_variables = n_model_inputs + n_desirable_outputs

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[n_model_inputs:] = -desirable_outputs[:, dmu_index]

        equality_matrix = np.zeros((1, n_variables))
        equality_matrix[0, :n_model_inputs] = model_inputs[:, dmu_index]
        equality_rhs = np.array([1.0])

        inequality_matrix = np.zeros((n_dmus, n_variables))
        inequality_matrix[:, :n_model_inputs] = -model_inputs.T
        inequality_matrix[:, n_model_inputs:] = desirable_outputs.T
        inequality_rhs = np.zeros(n_dmus)

        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"交叉效率自评求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        return -float(solution.fun)

    def _solve_secondary_objective(self, model_inputs: np.ndarray,
                                   desirable_outputs: np.ndarray, dmu_index: int,
                                   self_efficiency: float) -> tuple[np.ndarray, np.ndarray]:
        """求解 Doyle-Green 二级目标，返回该 DMU 的输入/产出权重。

            aggressive: min Σ_r u_r (Σ_{j≠d} y_rj)
            benevolent: max Σ_r u_r (Σ_{j≠d} y_rj)
            s.t. Σ_i v_i (Σ_{j≠d} x_ij) = 1
                 Σ_r u_r y_rd - E_dd·Σ_i v_i x_id = 0
                 Σ_r u_r y_rj - Σ_i v_i x_ij ≤ 0（j≠d）
                 u, v ≥ 0

        参数:
            model_inputs: (m, n) 输入块（含非期望产出）。
            desirable_outputs: (s, n) 期望产出。
            dmu_index: 被评价 DMU 的列下标。
            self_efficiency: 已固定的 CCR 自评效率。

        返回:
            (input_weights, output_weights)，长度分别为 m 与 s。

        副作用:
            无；求解一个线性规划。
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        n_variables = n_model_inputs + n_desirable_outputs

        peer_mask = np.ones(n_dmus, dtype=bool)
        peer_mask[dmu_index] = False
        peer_input_sums = np.sum(model_inputs[:, peer_mask], axis=1)
        peer_output_sums = np.sum(desirable_outputs[:, peer_mask], axis=1)

        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[n_model_inputs:] = (
            peer_output_sums if self.secondary_objective == "aggressive"
            else -peer_output_sums
        )

        equality_matrix = np.zeros((2, n_variables))
        equality_matrix[0, :n_model_inputs] = peer_input_sums
        equality_matrix[1, :n_model_inputs] = -self_efficiency * model_inputs[:, dmu_index]
        equality_matrix[1, n_model_inputs:] = desirable_outputs[:, dmu_index]
        equality_rhs = np.array([1.0, 0.0])

        inequality_matrix = np.zeros((n_dmus - 1, n_variables))
        inequality_matrix[:, :n_model_inputs] = -model_inputs[:, peer_mask].T
        inequality_matrix[:, n_model_inputs:] = desirable_outputs[:, peer_mask].T
        inequality_rhs = np.zeros(n_dmus - 1)

        solution = solve_linear_program(
            objective_coefficients,
            inequality_matrix=inequality_matrix, inequality_rhs=inequality_rhs,
            equality_matrix=equality_matrix, equality_rhs=equality_rhs,
            error_context=f"交叉效率二级目标求解失败（第 {dmu_index + 1} 个 DMU）",
        )
        input_weights = solution.x[:n_model_inputs]
        output_weights = solution.x[n_model_inputs:]
        return input_weights, output_weights


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    secondary_objective: str
    efficiency_tolerance: float
    result_file: str | None
    matrix_file: str | None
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
            model = CrossEfficiencyModel(
                secondary_objective=prepared_run.secondary_objective,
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
        try:
            if prepared_run.result_file:
                result.write_csv(prepared_run.result_file)
                print(f"\n结果已写入: {prepared_run.result_file}")
            if prepared_run.matrix_file:
                result.write_matrix_csv(prepared_run.matrix_file)
                print(f"交叉效率矩阵已写入: {prepared_run.matrix_file}")
        except OSError as exc:
            print(f"错误: 无法写入结果文件: {exc}", file=sys.stderr)
            return 1
        return 0

    @classmethod
    def _create_argument_parser(cls) -> argparse.ArgumentParser:
        """构造命令行参数解析器。"""
        argument_parser = argparse.ArgumentParser(
            description="交叉效率 DEA（CCR 乘数型 + Doyle-Green 二级目标）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python cross_efficiency.py\n"
                "  python cross_efficiency.py --demo --objective benevolent\n"
                "  python cross_efficiency.py data.xlsx --matrix-file 矩阵.csv\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--objective", choices=("aggressive", "benevolent"),
                                     default=None,
                                     help="二级目标: aggressive=进取型, benevolent=仁慈型；"
                                          "缺省用 SECONDARY_OBJECTIVE")
        argument_parser.add_argument("--matrix-file", metavar="文件", default=None,
                                     help="完整交叉效率矩阵 CSV（长表）；缺省用 MATRIX_FILE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定自评有效的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        secondary_objective = (
            arguments.objective if arguments.objective is not None
            else SECONDARY_OBJECTIVE
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        matrix_file = (
            arguments.matrix_file if arguments.matrix_file is not None else MATRIX_FILE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            secondary_objective=secondary_objective,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            matrix_file=matrix_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
