#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simar-Wilson Bootstrap DEA 脚本。

方法（Simar & Wilson 1998，同质平滑 bootstrap）：
  1. 用输入导向径向 DEA（CRS/VRS）计算原始效率 θ_i；
  2. 对效率分布做平滑重抽样（双边反射到 [0, 1] 内并做方差校正）：
        θ* = β + h·ε（超过 1 时反射为 2-θ*）
        θ** = β̄ + (θ* - β̄) / sqrt(1 + h²/σ²)
     其中 β 为从原始效率中有放回抽取的样本，h 为平滑带宽；
  3. 生成伪数据 x*_i = (θ_i/θ**_i)·x_i，y*_i = y_i（非期望产出随投入块缩放），
     在伪样本上重新求解 DEA，得到 bootstrap 效率；
  4. 重复 B 次，计算偏差、偏差校正得分与百分位置信区间。

  - 默认自动带宽采用 Silverman 经验规则，也可手动指定；h=0 表示不平滑；
  - 非期望产出按“投入方向”并入投入块（越少越好）；
  - 这是同质 bootstrap，不处理环境变量或异质前沿；校正得分可能超过 1。

结构：
  - 顶部【用户配置区】：数据路径、B、置信水平、随机种子与带宽；
  - dea_core.py      数据读取与校验、报表/CSV 辅助、线性规划求解；
  - BootstrapDEAModel  平滑重抽样与统计量；
  - BootstrapDEAResult 结果、控制台报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口。

用法：
  python bootstrap_dea.py                    # 使用文件顶部配置区
  python bootstrap_dea.py --demo             # 内置 4 城市 × 3 年示例
  python bootstrap_dea.py 数据.xlsx --repetitions 1000 --seed 42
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
RETURNS_TO_SCALE = "crs"     # "crs"=规模报酬不变，"vrs"=规模报酬可变
BOOTSTRAP_REPETITIONS = 200  # bootstrap 重复次数 B（正式分析建议 1000+）
CONFIDENCE_LEVEL = 0.95      # 置信区间水平
RANDOM_SEED = 2026           # 随机种子；None 表示不固定
SMOOTHING_BANDWIDTH = None   # None=Silverman 自动带宽；0=不平滑；正数=手动带宽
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
        result_file=RESULT_FILE,
    ),
    script_directory=os.path.dirname(os.path.abspath(__file__)),
)


@dataclass(frozen=True)
class BootstrapSettings:
    """Simar-Wilson bootstrap 的模型设置。"""

    returns_to_scale: str = RETURNS_TO_SCALE
    repetitions: int = BOOTSTRAP_REPETITIONS
    confidence_level: float = CONFIDENCE_LEVEL
    random_seed: int | None = RANDOM_SEED
    smoothing_bandwidth: float | None = SMOOTHING_BANDWIDTH
    efficiency_tolerance: float = EFFICIENCY_TOLERANCE


@dataclass
class BootstrapDEAResult:
    """一次 Bootstrap DEA 的结果，含报表与 CSV 导出。"""

    dmu_names: list[str]
    original_scores: np.ndarray              # 原始径向效率 θ
    bootstrap_means: np.ndarray              # bootstrap 均值
    biases: np.ndarray                       # bootstrap 偏差
    corrected_scores: np.ndarray             # 偏差校正得分
    standard_errors: np.ndarray              # bootstrap 标准误
    confidence_lower: np.ndarray             # 百分位区间下限
    confidence_upper: np.ndarray             # 百分位区间上限
    efficiency_mask: np.ndarray              # 原始效率 = 1
    ranks: np.ndarray                        # 按校正得分排名
    repetitions: int
    confidence_level: float
    smoothing_bandwidth: float
    returns_to_scale: str
    notes: list[str] = field(default_factory=list)

    def to_records(self) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条 CSV 记录。"""
        records = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            records.append({
                "dmu": dmu_name,
                "original_score": round_score(self.original_scores[dmu_index]),
                "bias": round_score(self.biases[dmu_index]),
                "corrected_score": round_score(self.corrected_scores[dmu_index]),
                "standard_error": round_score(self.standard_errors[dmu_index]),
                "confidence_lower": round_score(self.confidence_lower[dmu_index]),
                "confidence_upper": round_score(self.confidence_upper[dmu_index]),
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
        confidence_percent = int(round(self.confidence_level * 100))
        report_lines = [
            f"模型: Simar-Wilson Bootstrap DEA | 输入导向径向 | "
            f"{returns_to_scale_description} | B={self.repetitions} | "
            f"{confidence_percent}% 百分位区间"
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
        bandwidth_description = (
            "不平滑" if self.smoothing_bandwidth <= 0
            else f"h={self.smoothing_bandwidth:.{SCORE_DECIMALS}f}"
        )
        report_lines.append(f"平滑带宽: {bandwidth_description}")
        report_lines.append("")

        table_header = [
            "DMU", "原始得分", "偏差", "校正得分",
            f"{confidence_percent}% 区间", "排名",
        ]
        table_rows = []
        for dmu_index, dmu_name in enumerate(self.dmu_names):
            interval = (
                f"{round_score(self.confidence_lower[dmu_index]):.{SCORE_DECIMALS}f}"
                f" ~ "
                f"{round_score(self.confidence_upper[dmu_index]):.{SCORE_DECIMALS}f}"
            )
            table_rows.append([
                dmu_name,
                f"{round_score(self.original_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.biases[dmu_index]):.{SCORE_DECIMALS}f}",
                f"{round_score(self.corrected_scores[dmu_index]):.{SCORE_DECIMALS}f}",
                interval,
                str(int(self.ranks[dmu_index])),
            ])
        report_lines.append(format_table(table_header, table_rows))
        report_lines.append("")

        efficient_dmu_names = [self.dmu_names[i] for i in np.flatnonzero(self.efficiency_mask)]
        report_lines.append(
            f"原始有效 DMU（θ = 1）共 {len(efficient_dmu_names)} 个: "
            f"{'、'.join(efficient_dmu_names) if efficient_dmu_names else '无'}"
        )
        average_original = round_score(float(np.mean(self.original_scores)))
        average_corrected = round_score(float(np.mean(self.corrected_scores)))
        report_lines.append(
            f"平均原始得分: {average_original:.{SCORE_DECIMALS}f} | "
            f"平均校正得分: {average_corrected:.{SCORE_DECIMALS}f}"
        )
        report_lines.append(
            "说明: 同质 bootstrap 不处理环境变量或异质前沿；"
            "置信区间为 bootstrap 百分位区间"
        )
        if column_names.undesirable_output_columns:
            report_lines.append("说明: 非期望产出按投入方向处理（越少越好）")
        report_lines.extend(f"提示: {note}" for note in self.notes[:10])
        if len(self.notes) > 10:
            report_lines.append(f"提示: 其余 {len(self.notes) - 10} 条类似提示已省略")
        return "\n".join(report_lines)


class BootstrapDEAModel:
    """Simar-Wilson 同质平滑 bootstrap。

    参数:
        settings: 模型设置；None 时使用默认的 BootstrapSettings。
    """

    def __init__(self, settings: BootstrapSettings | None = None) -> None:
        """校验并保存 bootstrap 设置。

        参数:
            settings: 模型设置；None 时使用 BootstrapSettings() 的默认值。

        副作用:
            无；仅校验参数。
        """
        settings = settings if settings is not None else BootstrapSettings()
        returns_to_scale = settings.returns_to_scale.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if not isinstance(settings.repetitions, int) or settings.repetitions < 1:
            raise ValueError("repetitions 必须为不小于 1 的整数")
        if not 0 < settings.confidence_level < 1:
            raise ValueError("confidence_level 必须在 (0, 1) 内")
        if (settings.smoothing_bandwidth is not None
                and settings.smoothing_bandwidth < 0):
            raise ValueError("smoothing_bandwidth 必须为非负数或 None")
        if settings.efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.settings = settings
        self.returns_to_scale = returns_to_scale
        self.repetitions = settings.repetitions
        self.confidence_level = float(settings.confidence_level)
        self.random_seed = settings.random_seed
        self.smoothing_bandwidth = settings.smoothing_bandwidth
        self.efficiency_tolerance = float(settings.efficiency_tolerance)

    def solve(self, data: DEAData) -> BootstrapDEAResult:
        """计算原始效率、bootstrap 分布、偏差校正与置信区间。

        处理逻辑：输入导向径向 DEA 求原始得分 → 平滑重抽样并生成伪样本重估 →
        汇总偏差、偏差校正得分与百分位区间。

        参数:
            data: 已完成 IO 校验的 DEAData。

        返回:
            BootstrapDEAResult，包含原始/校正得分、偏差、标准误与置信区间。

        副作用:
            无；共求解 (B+1)×n 个线性规划，不修改输入数据。
        """
        n_dmus = data.input_matrix.shape[1]
        if n_dmus < 2:
            raise ValueError("Bootstrap DEA 至少需要 2 个 DMU")
        radial_model = self._build_radial_model()
        original_scores = radial_model.solve(data).standard_scores
        bandwidth = self._resolve_bandwidth(original_scores)
        bootstrap_scores = self._generate_bootstrap_scores(
            data, original_scores, radial_model, bandwidth
        )
        return self._summarize_bootstrap(
            data, original_scores, bootstrap_scores, bandwidth
        )

    def _build_radial_model(self) -> RadialModel:
        """构造输入导向标准径向 DEA 模型。

        返回:
            使用当前 RTS 与容差的 RadialModel。

        副作用:
            无。
        """
        return RadialModel(
            orientation="input",
            returns_to_scale=self.returns_to_scale,
            score_mode="standard",
            efficiency_tolerance=self.efficiency_tolerance,
        )

    def _generate_bootstrap_scores(self, data: DEAData, original_scores: np.ndarray,
                                   radial_model: RadialModel,
                                   bandwidth: float) -> np.ndarray:
        """生成 B 次平滑 bootstrap 的伪样本效率。

        处理逻辑：每次重复重抽样原始效率 → 平滑、双边反射与方差校正 →
        生成伪数据 → 在伪样本上重估 DEA。

        参数:
            data: 原始数据，提供指标矩阵与 DMU 名称。
            original_scores: 原始输入导向径向效率。
            radial_model: 已构造的径向 DEA 模型。
            bandwidth: 平滑带宽（0 表示不平滑）。

        返回:
            (B, n) bootstrap 效率矩阵。

        副作用:
            无；每次重复求解 n 个线性规划。
        """
        n_dmus = len(original_scores)
        rng = np.random.default_rng(self.random_seed)
        variance = float(np.var(original_scores, ddof=1)) if n_dmus > 1 else 0.0

        bootstrap_scores = np.empty((self.repetitions, n_dmus))
        for repetition in range(self.repetitions):
            resampled_scores = rng.choice(original_scores, size=n_dmus, replace=True)
            if bandwidth > 0:
                drawn_scores = resampled_scores + bandwidth * rng.standard_normal(n_dmus)
                drawn_scores = np.where(drawn_scores > 1.0, 2.0 - drawn_scores, drawn_scores)
                drawn_scores = np.where(drawn_scores < 0.0, -drawn_scores, drawn_scores)
                drawn_scores = np.clip(drawn_scores, 1e-12, 1.0)
                correction = (
                    np.sqrt(1.0 + bandwidth ** 2 / variance) if variance > 0 else 1.0
                )
                resampled_mean = float(np.mean(resampled_scores))
                smoothed_scores = resampled_mean + (
                    drawn_scores - resampled_mean
                ) / correction
                smoothed_scores = np.clip(smoothed_scores, 1e-12, 1.0)
            else:
                smoothed_scores = resampled_scores

            scaling_factors = original_scores / smoothed_scores
            pseudo_data = DEAData(
                data.dmu_names,
                data.input_matrix * scaling_factors,
                data.desirable_output_matrix,
                data.undesirable_output_matrix * scaling_factors,
            )
            bootstrap_scores[repetition] = radial_model.solve(
                pseudo_data
            ).standard_scores
        return bootstrap_scores

    def _summarize_bootstrap(self, data: DEAData, original_scores: np.ndarray,
                             bootstrap_scores: np.ndarray,
                             bandwidth: float) -> BootstrapDEAResult:
        """汇总 bootstrap 偏差、校正得分与置信区间。

        参数:
            data: 原始数据，提供 DMU 名称。
            original_scores: 原始效率。
            bootstrap_scores: (B, n) bootstrap 效率矩阵。
            bandwidth: 实际使用的平滑带宽。

        返回:
            BootstrapDEAResult。

        副作用:
            无。
        """
        n_dmus = len(original_scores)
        bootstrap_means = np.mean(bootstrap_scores, axis=0)
        biases = bootstrap_means - original_scores
        corrected_scores = original_scores - biases
        standard_errors = (
            np.std(bootstrap_scores, axis=0, ddof=1) if self.repetitions > 1
            else np.zeros(n_dmus)
        )
        alpha = (1.0 - self.confidence_level) / 2.0
        confidence_lower = np.quantile(bootstrap_scores, alpha, axis=0)
        confidence_upper = np.quantile(bootstrap_scores, 1.0 - alpha, axis=0)
        efficiency_mask = np.asarray(
            original_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        ranks = assign_ranks_with_ties(corrected_scores)

        notes: list[str] = []
        if bandwidth <= 0:
            notes.append("平滑带宽为 0：使用经验 bootstrap（不平滑）")
        if np.any(corrected_scores > 1.0 + self.efficiency_tolerance):
            notes.append("部分偏差校正得分超过 1，这是 bootstrap 校正的已知现象")

        return BootstrapDEAResult(
            dmu_names=data.dmu_names,
            original_scores=original_scores,
            bootstrap_means=bootstrap_means,
            biases=biases,
            corrected_scores=corrected_scores,
            standard_errors=standard_errors,
            confidence_lower=confidence_lower,
            confidence_upper=confidence_upper,
            efficiency_mask=efficiency_mask,
            ranks=ranks,
            repetitions=self.repetitions,
            confidence_level=self.confidence_level,
            smoothing_bandwidth=bandwidth,
            returns_to_scale=self.returns_to_scale,
            notes=notes,
        )

    def _resolve_bandwidth(self, scores: np.ndarray) -> float:
        """解析平滑带宽；None 使用 Silverman 经验规则。

        处理逻辑：用户给定则使用；否则按 Silverman 规则由样本标准差、
        四分位距与样本量计算。

        参数:
            scores: 原始效率得分。

        返回:
            平滑带宽 h。

        副作用:
            无。
        """
        if self.smoothing_bandwidth is not None:
            return float(self.smoothing_bandwidth)
        standard_deviation = float(np.std(scores, ddof=1))
        if standard_deviation <= 0:
            return 0.0
        interquartile_range = float(
            np.quantile(scores, 0.75) - np.quantile(scores, 0.25)
        )
        scale = min(standard_deviation, interquartile_range / 1.34) \
            if interquartile_range > 0 else standard_deviation
        return 0.9 * scale * len(scores) ** (-0.2)


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
    returns_to_scale: str
    repetitions: int
    confidence_level: float
    random_seed: int | None
    smoothing_bandwidth: float | None
    efficiency_tolerance: float
    result_file: str | None
    source_description: str


class CommandLineApplication:
    """命令行应用入口：解析参数（缺省回落到文件顶部配置区），执行 Bootstrap 并输出结果。"""

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """执行一次完整流程。"""
        argument_parser = cls._create_argument_parser()
        arguments = argument_parser.parse_args(argv)
        try:
            prepared_run = cls._prepare_run(arguments)
            model = BootstrapDEAModel(
                BootstrapSettings(
                    returns_to_scale=prepared_run.returns_to_scale,
                    repetitions=prepared_run.repetitions,
                    confidence_level=prepared_run.confidence_level,
                    random_seed=prepared_run.random_seed,
                    smoothing_bandwidth=prepared_run.smoothing_bandwidth,
                    efficiency_tolerance=prepared_run.efficiency_tolerance,
                )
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
            description="Simar-Wilson Bootstrap DEA（输入导向径向，平滑重抽样）；"
                        "不带参数时使用文件顶部配置区",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "示例:\n"
                "  python bootstrap_dea.py\n"
                "  python bootstrap_dea.py --demo --repetitions 50\n"
                "  python bootstrap_dea.py data.xlsx --repetitions 1000 --seed 42\n"
            ),
        )
        DATA_COMMAND_LINE.add_arguments(argument_parser)
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--repetitions", type=int, default=None,
                                     help="bootstrap 重复次数；缺省用 BOOTSTRAP_REPETITIONS")
        argument_parser.add_argument("--confidence", type=float, default=None,
                                     help="置信区间水平；缺省用 CONFIDENCE_LEVEL")
        argument_parser.add_argument("--seed", type=int, default=None,
                                     help="随机种子；缺省用 RANDOM_SEED")
        argument_parser.add_argument("--bandwidth", type=float, default=None,
                                     help="平滑带宽；缺省用 SMOOTHING_BANDWIDTH（None=自动，0=不平滑）")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定 θ = 1 的容差（默认 {EFFICIENCY_TOLERANCE}）")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。"""
        returns_to_scale = (
            arguments.returns_to_scale if arguments.returns_to_scale is not None
            else RETURNS_TO_SCALE
        )
        repetitions = (
            arguments.repetitions if arguments.repetitions is not None
            else BOOTSTRAP_REPETITIONS
        )
        confidence_level = (
            arguments.confidence if arguments.confidence is not None else CONFIDENCE_LEVEL
        )
        random_seed = arguments.seed if arguments.seed is not None else RANDOM_SEED
        smoothing_bandwidth = (
            arguments.bandwidth if arguments.bandwidth is not None
            else SMOOTHING_BANDWIDTH
        )
        efficiency_tolerance = (
            arguments.tolerance if arguments.tolerance is not None else EFFICIENCY_TOLERANCE
        )
        prepared_data = DATA_COMMAND_LINE.prepare(arguments)
        return PreparedRun(
            data=prepared_data.data,
            column_names=prepared_data.column_names,
            returns_to_scale=returns_to_scale,
            repetitions=repetitions,
            confidence_level=confidence_level,
            random_seed=random_seed,
            smoothing_bandwidth=smoothing_bandwidth,
            efficiency_tolerance=efficiency_tolerance,
            result_file=prepared_data.result_file,
            source_description=prepared_data.source_description,
        )


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
