#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""超效率 SBM（Slack-Based Measure）数据包络分析脚本。

模型：
  1. 标准 SBM（Tone 2001，非导向）：效率得分 ρ ∈ (0, 1]，有效单元为 1；
  2. 超效率 SBM（Tone 2002，非导向）：对 ρ = 1 的单元，将其自身移出参考集
     后重解，并要求投影点不优于自身（x̄ ≥ x₀、ȳ ≤ y₀），得分 δ ≥ 1；非有效
     单元沿用标准 SBM 得分（两阶段法）；
  3. 非期望产出：按“投入方向”处理（并入投入块，越少越好），保证排序一致。

结构：
  - 顶部【用户配置区】：数据路径与投入/期望产出/非期望产出变量；
  - DEAData       读取 CSV/Excel 并校验数据；
  - SBMModel      标准 SBM 与超效率 SBM 求解；
  - DEAResult     结果、控制台报表与 CSV 导出；
  - CommandLineApplication 命令行应用入口（解析参数、调用模型、输出结果）。

数据：CSV / Excel（.xlsx/.xlsm）均可；每个 DMU 一行；所有指标须为正数。
面板数据中 DMU 是“城市-年份”观测，可用多列自动拼接名称。

用法：
  python super_sbm.py                       # 使用文件顶部配置区
  python super_sbm.py --demo                # 内置 4 城市 × 3 年示例
  python super_sbm.py 数据.xlsx --input-columns 资本 劳动 --desirable-output-columns GDP --undesirable-output-columns 废水
"""

# ruff: noqa: E402  # 按需求把数据路径与变量配置区放在文件最前部，依赖 import 位于其后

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
RESULT_FILE = None           # 结果 CSV 输出路径，如 "dea_results.csv"；None 表示不导出
# ==========================================================================

import argparse
import csv
import os
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.worksheet import Worksheet
from scipy.optimize import linprog

EFFICIENCY_TOLERANCE = 1e-6  # 判定 DMU 是否有效的默认容差
SCORE_DECIMALS = 6           # 得分展示与排名比较保留的小数位
MIN_SCALING_FACTOR = 1e-12   # Charnes-Cooper 变换中缩放因子的下限


@dataclass(frozen=True)
class ColumnNames:
    """一次运行使用的列名：DMU 标识列与三组指标列。"""

    dmu_columns: tuple[str, ...] = ()
    input_columns: tuple[str, ...] = ()
    desirable_output_columns: tuple[str, ...] = ()
    undesirable_output_columns: tuple[str, ...] = ()


class DEAData:
    """DMU 数据：名称与投入/期望产出/非期望产出矩阵，负责读取与校验。

    属性:
        dmu_names: DMU 名称（长度 n）
        input_matrix: (m, n) 投入矩阵
        desirable_output_matrix: (g, n) 期望产出矩阵
        undesirable_output_matrix: (b, n) 非期望产出矩阵；没有时为 (0, n)
    """

    def __init__(self, dmu_names: Sequence[str] | None, input_matrix: ArrayLike,
                 desirable_output_matrix: ArrayLike,
                 undesirable_output_matrix: ArrayLike | None = None) -> None:
        """构造并校验数据；所有指标须为正数。

        参数:
            dmu_names: 长度 n 的 DMU 名称序列，None 时自动生成
            input_matrix: (m, n) 投入矩阵
            desirable_output_matrix: (g, n) 期望产出矩阵
            undesirable_output_matrix: (b, n) 非期望产出矩阵，可为 None 或空
        异常:
            ValueError：形状不一致、非正数、NaN/Inf、名称重复或为空
        """
        input_matrix = self._validate_matrix(input_matrix, "投入")
        desirable_output_matrix = self._validate_matrix(desirable_output_matrix, "期望产出")
        if input_matrix.shape[1] != desirable_output_matrix.shape[1]:
            raise ValueError(
                f"投入与期望产出的 DMU 数量不一致: "
                f"{input_matrix.shape[1]} vs {desirable_output_matrix.shape[1]}"
            )
        n_dmus = input_matrix.shape[1]
        if undesirable_output_matrix is None or np.size(undesirable_output_matrix) == 0:
            undesirable_output_matrix = np.zeros((0, n_dmus))
        else:
            undesirable_output_matrix = self._validate_matrix(undesirable_output_matrix, "非期望产出")
            if undesirable_output_matrix.shape[1] != n_dmus:
                raise ValueError(
                    f"非期望产出与投入的 DMU 数量不一致: "
                    f"{undesirable_output_matrix.shape[1]} vs {n_dmus}"
                )

        self.dmu_names = self._validate_dmu_names(dmu_names, n_dmus)
        self.input_matrix = input_matrix
        self.desirable_output_matrix = desirable_output_matrix
        self.undesirable_output_matrix = undesirable_output_matrix

    @classmethod
    def from_file(cls, path: str, sheet_selector: int | str | None,
                  column_names: ColumnNames) -> "DEAData":
        """从 CSV/Excel 数据表（首行表头）构造 DEAData。

        参数:
            path: 数据文件路径（.csv/.xlsx/.xlsm）
            sheet_selector: Excel 工作表名或序号；CSV 忽略
            column_names: 列名定义（DMU 标识列 + 三组指标列）
        返回:
            DEAData
        副作用:
            读取文件；不写文件
        """
        raw_rows = cls._read_rows(path, sheet_selector)
        column_titles, data_rows = cls._normalize_table(raw_rows)
        dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix = (
            cls._parse_table(column_titles, data_rows, column_names)
        )
        return cls(dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix)

    @classmethod
    def demo(cls) -> "DEAData":
        """内置 4 个城市 × 3 年的面板示例数据。

        返回:
            DEAData（2 投入、2 期望产出、1 非期望产出）
        """
        demo_rows = [
            ("110000", 2021, 800, 600, 1000, 300, 120),
            ("110000", 2022, 850, 620, 1080, 320, 110),
            ("110000", 2023, 900, 650, 1170, 345, 100),
            ("120000", 2021, 500, 400, 600, 180, 150),
            ("120000", 2022, 520, 420, 640, 190, 140),
            ("120000", 2023, 550, 440, 690, 205, 130),
            ("310000", 2021, 780, 700, 950, 340, 130),
            ("310000", 2022, 820, 730, 1020, 360, 115),
            ("310000", 2023, 870, 760, 1100, 385, 105),
            ("440100", 2021, 650, 520, 720, 230, 170),
            ("440100", 2022, 690, 545, 780, 250, 160),
            ("440100", 2023, 730, 570, 840, 270, 150),
        ]
        dmu_names = [f"{city_code}-{year}" for city_code, year, *_ in demo_rows]
        input_matrix = np.array([[row[2], row[3]] for row in demo_rows], dtype=float).T
        desirable_output_matrix = np.array(
            [[row[4], row[5]] for row in demo_rows], dtype=float
        ).T
        undesirable_output_matrix = np.array(
            [[row[6]] for row in demo_rows], dtype=float
        ).T
        return cls(dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix)

    @classmethod
    def _read_rows(cls, path: str, sheet_selector: int | str | None) -> list[list[str]]:
        """按扩展名选择读取器；.xls 给出转换提示。

        参数:
            path: 数据文件路径
            sheet_selector: Excel 工作表名或序号；CSV 忽略
        返回:
            原始单元格行（字符串）
        """
        file_extension = os.path.splitext(path)[1].lower()
        if file_extension in (".xlsx", ".xlsm"):
            return cls._read_excel(path, sheet_selector)
        if file_extension == ".xls":
            raise ValueError("不支持旧版 .xls 文件，请在 Excel 中另存为 .xlsx 后重试")
        return cls._read_csv(path)

    @staticmethod
    def _read_csv(path: str) -> list[list[str]]:
        """依次尝试 UTF-8(带 BOM) 与 GB18030 读取 CSV。

        参数:
            path: CSV 文件路径
        返回:
            原始单元格行（字符串）
        副作用:
            读取文件；失败时抛 ValueError（含路径上下文）
        """
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                with open(path, "r", encoding=encoding, newline="") as file_handle:
                    return [list(row) for row in csv.reader(file_handle)]
            except UnicodeDecodeError:
                continue
            except (OSError, csv.Error) as exc:
                raise ValueError(f"无法读取 CSV 文件 '{path}': {exc}") from exc
        raise ValueError(f"无法识别文件编码（已尝试 UTF-8 与 GB18030）: {path}")

    @staticmethod
    def _read_excel(path: str, sheet_selector: int | str | None) -> list[list[str]]:
        """读取 Excel 指定工作表。

        参数:
            path: Excel 文件路径（.xlsx/.xlsm）
            sheet_selector: 工作表名或序号（0 开始）
        返回:
            原始单元格行（字符串）
        副作用:
            只读打开文件，并在 finally 中关闭工作簿
        """
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:  # openpyxl 对损坏文件抛出的异常类型较杂，此处统一转换
            raise ValueError(f"无法读取 Excel 文件 '{path}': {exc}") from exc
        try:
            worksheet = DEAData._select_worksheet(workbook, sheet_selector)
            return [[DEAData._cell_to_text(value) for value in row]
                    for row in worksheet.iter_rows(values_only=True)]
        finally:
            workbook.close()

    @staticmethod
    def _select_worksheet(workbook: Workbook, sheet_selector: int | str | None) -> Worksheet:
        """按名称或序号（0 开始）定位工作表。

        参数:
            workbook: 已打开的工作簿
            sheet_selector: 工作表序号、名称，或 None（默认第一个）
        返回:
            目标 Worksheet
        """
        if sheet_selector is None:
            sheet_selector = 0
        if isinstance(sheet_selector, str) and sheet_selector.strip().isdigit():
            sheet_selector = int(sheet_selector.strip())
        if isinstance(sheet_selector, int):
            if not 0 <= sheet_selector < len(workbook.worksheets):
                worksheet_titles = [worksheet.title for worksheet in workbook.worksheets]
                raise ValueError(
                    f"工作表序号 {sheet_selector} 超出范围，共 {len(worksheet_titles)} 个: "
                    f"{worksheet_titles}"
                )
            return workbook.worksheets[sheet_selector]
        if str(sheet_selector) not in workbook.sheetnames:
            raise ValueError(f"工作表 '{sheet_selector}' 不存在，可选: {workbook.sheetnames}")
        return workbook[str(sheet_selector)]

    @staticmethod
    def _normalize_table(raw_rows: Iterable[Iterable[object]]) -> tuple[list[str], list[list[str]]]:
        """单元格转文本、去空行、去尾部空列、校验表头。

        参数:
            raw_rows: 文件读取得到的原始行
        返回:
            (表头, 数据行)；单元格均为字符串
        """
        table_rows = [[DEAData._cell_to_text(cell) for cell in row] for row in raw_rows]
        table_rows = [row for row in table_rows if any(row)]
        if len(table_rows) < 2:
            raise ValueError("数据至少需要 1 行表头 + 1 行数据")
        column_titles = table_rows[0]
        while column_titles and not column_titles[-1]:
            column_titles.pop()
        if not column_titles:
            raise ValueError("数据表头为空")
        duplicate_titles = [name for name, count in Counter(column_titles).items() if count > 1]
        if duplicate_titles:
            raise ValueError(f"表头存在重复列名: {duplicate_titles}")
        return column_titles, table_rows[1:]

    @staticmethod
    def _parse_table(column_titles: list[str], data_rows: list[list[str]],
                     column_names: ColumnNames) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        """校验列名并解析出 DMU 名称与三组矩阵。

        参数:
            column_titles: 表头列名
            data_rows: 数据行（字符串单元格）
            column_names: DMU 标识列与三组指标列的定义
        返回:
            (dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix)；
            未配置非期望产出时 undesirable_output_matrix 形状为 (0, n)
        """
        dmu_columns = list(column_names.dmu_columns)
        input_columns = list(column_names.input_columns)
        desirable_output_columns = list(column_names.desirable_output_columns)
        undesirable_output_columns = list(column_names.undesirable_output_columns)
        if not input_columns or not desirable_output_columns:
            raise ValueError(
                "投入列（INPUT_COLUMNS）和期望产出列（DESIRABLE_OUTPUT_COLUMNS）不能为空"
            )

        indicator_columns = input_columns + desirable_output_columns + undesirable_output_columns
        duplicate_columns = [name for name, count in Counter(indicator_columns).items() if count > 1]
        if duplicate_columns:
            raise ValueError(f"投入/期望产出/非期望产出列名存在重复: {duplicate_columns}")
        missing_columns = [name for name in indicator_columns if name not in column_titles]
        if missing_columns:
            raise ValueError(f"数据中不存在列: {missing_columns}；可用列: {column_titles}")

        if dmu_columns:
            missing_dmu_columns = [name for name in dmu_columns if name not in column_titles]
            if missing_dmu_columns:
                raise ValueError(f"DMU 标识列不存在: {missing_dmu_columns}；可用列: {column_titles}")
            if set(dmu_columns) & set(indicator_columns):
                raise ValueError("DMU 标识列不能与指标列重复")
            auto_generate_names = False
        elif column_titles[0] not in indicator_columns:
            dmu_columns = [column_titles[0]]
            auto_generate_names = False
        else:
            auto_generate_names = True

        column_positions = {name: position for position, name in enumerate(column_titles)}
        dmu_names, input_values, desirable_output_values, undesirable_output_values = [], [], [], []
        for row_number, row in enumerate(data_rows, start=1):
            if len(row) < len(column_titles):
                raise ValueError(
                    f"数据第 {row_number} 行字段数不足（{len(row)} < {len(column_titles)}）"
                )
            if auto_generate_names:
                dmu_names.append(f"DMU{row_number}")
            else:
                dmu_key_parts = [
                    DEAData._cell_to_text(row[column_positions[name]]) for name in dmu_columns
                ]
                if any(not part for part in dmu_key_parts):
                    raise ValueError(f"数据第 {row_number} 行的 DMU 标识存在空值")
                dmu_names.append("-".join(dmu_key_parts))
            input_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in input_columns
            ])
            desirable_output_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in desirable_output_columns
            ])
            undesirable_output_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in undesirable_output_columns
            ])

        n_dmus = len(dmu_names)
        return (
            dmu_names,
            np.asarray(input_values, dtype=float).T,
            np.asarray(desirable_output_values, dtype=float).T,
            (np.asarray(undesirable_output_values, dtype=float).T if undesirable_output_columns
             else np.zeros((0, n_dmus))),
        )

    @staticmethod
    def _validate_dmu_names(dmu_names: Sequence[str] | None, n_dmus: int) -> list[str]:
        """校验 DMU 名称数量、空值与唯一性；dmu_names 为 None 时自动生成。

        参数:
            dmu_names: 名称序列或 None
            n_dmus: DMU 数量
        返回:
            清理后的名称列表
        """
        if dmu_names is None:
            return [f"DMU{index + 1}" for index in range(n_dmus)]
        cleaned_names = [str(name).strip() for name in dmu_names]
        if len(cleaned_names) != n_dmus:
            raise ValueError(f"DMU 名称数量 ({len(cleaned_names)}) 与数据列数 ({n_dmus}) 不一致")
        if any(not name for name in cleaned_names):
            raise ValueError("DMU 名称存在空值")
        duplicate_names = [name for name, count in Counter(cleaned_names).items() if count > 1]
        if duplicate_names:
            raise ValueError(
                f"DMU 名称存在重复: {duplicate_names[:5]}；"
                "面板数据请把城市代码与年份一起作为 DMU 标识列"
            )
        return cleaned_names

    @staticmethod
    def _validate_matrix(matrix_values: ArrayLike, matrix_label: str) -> np.ndarray:
        """校验外部输入矩阵：二维、非空、有限、全为正数。

        参数:
            matrix_values: 外部传入的矩阵（列表/数组）
            matrix_label: 用于错误信息的指标类别
        返回:
            校验后的 float64 二维数组
        """
        matrix = np.asarray(matrix_values, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError(f"{matrix_label}矩阵必须是非空的二维数组（指标数 × DMU 数）")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{matrix_label}矩阵包含 NaN 或 Inf")
        if (matrix <= 0).any():
            raise ValueError(f"{matrix_label}存在非正数；SBM 要求全部指标为正数（> 0）")
        return matrix

    @staticmethod
    def _cell_to_text(cell_value: object) -> str:
        """单元格转字符串；整数值的浮点数去掉 .0（如 Excel 年份 2021.0 → 2021）。

        参数:
            cell_value: 原始单元格值
        返回:
            去除首尾空白的字符串
        """
        if cell_value is None:
            return ""
        if isinstance(cell_value, float) and cell_value.is_integer():
            return str(int(cell_value))
        return str(cell_value).strip()

    @staticmethod
    def _parse_number(cell_text: str, column_name: str, row_number: int) -> float:
        """解析数值单元格。

        参数:
            cell_text: 单元格文本
            column_name: 列名（用于错误信息）
            row_number: 数据行号（用于错误信息）
        返回:
            浮点数值；失败时抛出带定位信息的 ValueError
        """
        normalized_text = str(cell_text).strip().replace(",", "")
        try:
            return float(normalized_text)
        except ValueError as exc:
            raise ValueError(
                f"数据第 {row_number} 行 '{column_name}' 列不是数字: {cell_text!r}"
            ) from exc


@dataclass
class DEAResult:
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
    notes: list[str] = field(default_factory=list)

    def to_records(self, column_names: ColumnNames) -> list[dict[str, object]]:
        """把每个 DMU 展开成一条可直接写 CSV 的记录。

        参数:
            column_names: 三组指标列名，数量须与松弛矩阵一致
        返回:
            list[dict]，键为 dmu/final_score/standard_sbm_score/super_efficiency_score/
            efficient/rank 及 input_slack_*/desirable_output_slack_*/undesirable_output_slack_*
        """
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
                "final_score": self._round_score(self.final_scores[dmu_index]),
                "standard_sbm_score": self._round_score(self.standard_scores[dmu_index]),
                "super_efficiency_score": (
                    None if np.isnan(raw_super_score)
                    else self._round_score(raw_super_score)
                ),
                "efficient": int(self.efficiency_mask[dmu_index]),
                "rank": int(self.ranks[dmu_index]),
            }
            for indicator_index, column_name in enumerate(column_names.input_columns):
                record[f"input_slack_{column_name}"] = self._round_score(
                    self.input_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(column_names.desirable_output_columns):
                record[f"desirable_output_slack_{column_name}"] = self._round_score(
                    self.desirable_output_slacks[dmu_index, indicator_index]
                )
            for indicator_index, column_name in enumerate(column_names.undesirable_output_columns):
                record[f"undesirable_output_slack_{column_name}"] = self._round_score(
                    self.undesirable_output_slacks[dmu_index, indicator_index]
                )
            records.append(record)
        return records

    def write_csv(self, path: str, column_names: ColumnNames) -> None:
        """写出 UTF-8-BOM 编码的结果 CSV。

        参数:
            path: 输出文件路径
            column_names: 指标列名（用于生成松弛列）
        副作用:
            创建或覆盖 path 指向的文件
        """
        records = self.to_records(column_names)
        fieldnames = list(records[0].keys())
        with open(path, "w", encoding="utf-8-sig", newline="") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    def render_report(self, column_names: ColumnNames,
                      source_description: str | None = None) -> str:
        """生成控制台报表文本。

        参数:
            column_names: 报表中展示的变量名（投入/期望产出/非期望产出）
            source_description: 数据来源描述，可为 None
        返回:
            多行报表字符串
        副作用:
            无
        """
        if self.score_mode == "super":
            model_title, score_mode_description = "超效率 SBM（Tone 2002）", "前沿取值可超过 1"
        else:
            model_title, score_mode_description = "标准 SBM（Tone 2001）", "前沿取值最大为 1"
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
        report_lines.append(self._format_table(table_header, table_rows))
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

    @staticmethod
    def _round_score(score: float) -> float:
        """按 SCORE_DECIMALS 位小数取整，并把 -0.0 归一为 0.0。

        参数:
            score: 原始得分
        返回:
            保留 SCORE_DECIMALS 位小数的浮点数
        """
        rounded_score = round(float(score), SCORE_DECIMALS)
        return 0.0 if rounded_score == 0 else rounded_score

    @staticmethod
    def _display_width(text: str) -> int:
        """按终端显示宽度计算字符串长度（中日韩全角字符按 2 计）。

        参数:
            text: 待测文本
        返回:
            显示宽度
        """
        return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)

    @classmethod
    def _format_table(cls, table_header: list[str], table_rows: list[list[str]]) -> str:
        """生成等宽文本表格：首列左对齐，其余列右对齐。

        参数:
            table_header: 表头单元格
            table_rows: 数据单元格
        返回:
            多行表格字符串
        """
        all_rows = [table_header] + table_rows
        column_widths = [
            max(cls._display_width(row[column]) for row in all_rows)
            for column in range(len(table_header))
        ]
        formatted_lines = []
        for row_index, row in enumerate(all_rows):
            cells = []
            for column, cell in enumerate(row):
                padding = " " * (column_widths[column] - cls._display_width(cell))
                cells.append(cell + padding if column == 0 else padding + cell)
            formatted_lines.append("  ".join(cells))
            if row_index == 0:
                formatted_lines.append("  ".join("-" * width for width in column_widths))
        return "\n".join(formatted_lines)


class SBMModel:
    """标准 SBM（Tone 2001）与超效率 SBM（Tone 2002）求解器（非导向）。

    参数:
        returns_to_scale: "crs"（规模报酬不变）或 "vrs"（规模报酬可变）
        score_mode: "super"（有效前沿取值可超过 1）或 "standard"（最大为 1）
        efficiency_tolerance: 判定 DMU 是否有效的容差
    """

    def __init__(self, returns_to_scale: str = "crs", score_mode: str = "super",
                 efficiency_tolerance: float = EFFICIENCY_TOLERANCE) -> None:
        returns_to_scale = returns_to_scale.lower()
        score_mode = score_mode.lower()
        if returns_to_scale not in ("crs", "vrs"):
            raise ValueError("returns_to_scale 只能取 'crs' 或 'vrs'")
        if score_mode not in ("super", "standard"):
            raise ValueError("score_mode 只能取 'super' 或 'standard'")
        if efficiency_tolerance <= 0:
            raise ValueError("efficiency_tolerance 必须为正数")
        self.returns_to_scale = returns_to_scale
        self.score_mode = score_mode
        self.efficiency_tolerance = float(efficiency_tolerance)

    def solve(self, data: DEAData) -> DEAResult:
        """执行两阶段求解：标准 SBM → 对有效 DMU 追加超效率 SBM。

        参数:
            data: 已完成 IO 校验的 DEAData
        返回:
            DEAResult（得分、排名、松弛与提示）
        副作用:
            无；共求解 n 个标准 SBM 线性规划，并对每个有效 DMU 追加一个超效率规划
        """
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

        standard_scores = np.empty(n_dmus)
        augmented_input_slacks = np.empty((n_dmus, n_inputs + n_undesirable_outputs))
        desirable_output_slacks = np.empty((n_dmus, n_desirable_outputs))
        for dmu_index in range(n_dmus):
            standard_score, input_slacks, output_slacks = self._solve_standard_sbm(
                model_input_block, data.desirable_output_matrix, dmu_index
            )
            standard_scores[dmu_index] = standard_score
            augmented_input_slacks[dmu_index] = input_slacks
            desirable_output_slacks[dmu_index] = output_slacks

        efficiency_mask = np.asarray(
            standard_scores >= 1.0 - self.efficiency_tolerance, dtype=bool
        )
        super_efficiency_scores = np.full(n_dmus, np.nan)
        notes: list[str] = []

        if self.score_mode == "super":
            final_scores = standard_scores.copy()
            for dmu_index in np.flatnonzero(efficiency_mask):
                raw_super_score = self._solve_super_sbm(
                    model_input_block, data.desirable_output_matrix, int(dmu_index)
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
            ranks = self._assign_ranks_with_ties(final_scores)
        else:
            final_scores = np.minimum(standard_scores, 1.0)
            ranks = self._assign_ranks_with_ties(final_scores)

        return DEAResult(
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
            notes=notes,
        )

    def _solve_standard_sbm(self, model_inputs: np.ndarray, desirable_outputs: np.ndarray,
                            dmu_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        """求解第 dmu_index 个 DMU 的标准 SBM（Tone 2001）线性规划。

        分式规划经 Charnes-Cooper 变换后（变量 Λ = t·λ, S⁻ = t·s⁻, S⁺ = t·s⁺）：
            min  t - (1/m)·Σ_i S⁻_i / x_io
            s.t. XΛ + S⁻ - t·x_o = 0
                 YΛ - S⁺ - t·y_o = 0
                 t + (1/s)·Σ_r S⁺_r / y_ro = 1
                 ΣΛ - t = 0                         （仅 VRS）
                 Λ, S⁻, S⁺, t ≥ 0
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            dmu_index: 被评价 DMU 的列下标
        返回:
            (standard_score, input_slacks, desirable_output_slacks)，松弛已还原为原单位
        """
        n_model_inputs, n_dmus = model_inputs.shape
        n_desirable_outputs = desirable_outputs.shape[0]
        dmu_inputs = model_inputs[:, dmu_index]
        dmu_outputs = desirable_outputs[:, dmu_index]

        scale_column = n_dmus + n_model_inputs + n_desirable_outputs
        n_variables = scale_column + 1
        objective_coefficients = np.zeros(n_variables)
        objective_coefficients[n_dmus:n_dmus + n_model_inputs] = (
            -1.0 / (n_model_inputs * dmu_inputs)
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
            1.0 / (n_desirable_outputs * dmu_outputs)
        )
        constraint_matrix[normalization_row, scale_column] = 1.0
        constraint_rhs[normalization_row] = 1.0

        if self.returns_to_scale == "vrs":                              # 凸性约束
            convexity_row = normalization_row + 1
            constraint_matrix[convexity_row, :n_dmus] = 1.0
            constraint_matrix[convexity_row, scale_column] = -1.0

        variable_bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * n_variables
        # 此类 LP 约束少、规模小；实测关闭 presolve 明显更快且结果一致
        solution = linprog(objective_coefficients, A_eq=constraint_matrix, b_eq=constraint_rhs,
                           bounds=variable_bounds, method="highs",
                           options={"presolve": False})
        if not solution.success:
            raise RuntimeError(
                f"标准 SBM 求解失败（第 {dmu_index + 1} 个 DMU）: {solution.message}"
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
                         dmu_index: int) -> float:
        """求解第 dmu_index 个 DMU 的超效率 SBM（Tone 2002）线性规划。

        将 DMU 移出参考集，并要求投影点不优于自身（x̄ ≥ x_o, ȳ ≤ y_o）。
        经 Charnes-Cooper 变换（变量 X̄ = t·x̄, Ȳ = t·ȳ, Λ = t·λ）：
            min  (1/m)·Σ_i X̄_i / x_io
            s.t. X̄ ≥ X_{≠o}·Λ,   Ȳ ≤ Y_{≠o}·Λ
                 X̄ ≥ t·x_o,      Ȳ ≤ t·y_o            （自身水平约束）
                 (1/s)·Σ_r Ȳ_r / y_ro = 1
                 ΣΛ - t = 0                           （仅 VRS）
                 X̄, Ȳ, Λ, t ≥ 0
        参数:
            model_inputs: (m, n) 输入块（含非期望产出）
            desirable_outputs: (s, n) 期望产出
            dmu_index: 被评价 DMU 的列下标
        返回:
            超效率得分 δ（由自身水平约束可得 δ ≥ 1）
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
        objective_coefficients[:n_model_inputs] = 1.0 / (n_model_inputs * dmu_inputs)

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
            1.0 / (n_desirable_outputs * dmu_outputs)
        )
        equality_rhs[0] = 1.0
        if is_vrs:
            equality_matrix[1, lambda_start_column:scale_column] = 1.0
            equality_matrix[1, scale_column] = -1.0

        variable_bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * n_variables
        # 此类 LP 约束少、规模小；实测关闭 presolve 明显更快且结果一致
        solution = linprog(objective_coefficients, A_ub=inequality_matrix, b_ub=inequality_rhs,
                           A_eq=equality_matrix, b_eq=equality_rhs,
                           bounds=variable_bounds, method="highs",
                           options={"presolve": False})
        if not solution.success:
            raise RuntimeError(
                f"超效率 SBM 求解失败（第 {dmu_index + 1} 个 DMU）: {solution.message}"
            )
        return float(solution.fun)

    @staticmethod
    def _assign_ranks_with_ties(scores: np.ndarray) -> np.ndarray:
        """竞赛排名：得分高者名次靠前，并列取最小名次。

        参数:
            scores: 最终得分
        返回:
            与 scores 等长的整数名次数组
        """
        rounded_scores = np.round(np.asarray(scores, dtype=float), SCORE_DECIMALS)
        ranks = np.empty(rounded_scores.size, dtype=int)
        for index in range(rounded_scores.size):
            ranks[index] = 1 + int(np.count_nonzero(rounded_scores > rounded_scores[index]))
        return ranks


@dataclass
class PreparedRun:
    """一次运行所需的输入数据、列名定义与模型/输出设置。"""

    data: DEAData
    column_names: ColumnNames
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
            model = SBMModel(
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
                result.write_csv(prepared_run.result_file, prepared_run.column_names)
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
            description="超效率 SBM（Tone 2002）与标准 SBM（Tone 2001）计算；不带参数时使用文件顶部配置区",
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
        argument_parser.add_argument("data_file", nargs="?", default=None,
                                     help="数据文件路径（.csv/.xlsx/.xlsm）；缺省用 DATA_FILE")
        argument_parser.add_argument("--sheet", default=None,
                                     help="Excel 工作表名或序号；缺省用 EXCEL_SHEET")
        argument_parser.add_argument("--dmu-columns", "--dmu-cols", nargs="+", metavar="列名",
                                     default=None,
                                     help="DMU 标识列（可多列）；缺省用 DMU_COLUMNS")
        argument_parser.add_argument("--input-columns", "--inputs", nargs="+", metavar="列名",
                                     default=None,
                                     help="投入指标列；缺省用 INPUT_COLUMNS")
        argument_parser.add_argument("--desirable-output-columns", "--outputs",
                                     nargs="+", metavar="列名", default=None,
                                     help="期望产出列；缺省用 DESIRABLE_OUTPUT_COLUMNS")
        argument_parser.add_argument("--undesirable-output-columns", "--bad-outputs",
                                     nargs="+", metavar="列名", default=None,
                                     help="非期望产出列；缺省用 UNDESIRABLE_OUTPUT_COLUMNS（可为空）")
        argument_parser.add_argument("--returns-to-scale", "--rts",
                                     choices=("crs", "vrs"), default=None,
                                     help="规模报酬: crs=不变, vrs=可变；缺省用 RETURNS_TO_SCALE")
        argument_parser.add_argument("--score-mode", "--mode",
                                     choices=("super", "standard"), default=None,
                                     help="评分口径: super=可超过1, standard=最大为1；缺省用 SCORE_MODE")
        argument_parser.add_argument("--tolerance", "--tol", type=float, default=None,
                                     help=f"判定有效性的容差（默认 {EFFICIENCY_TOLERANCE}）")
        argument_parser.add_argument("--result-file", "--out", metavar="文件", default=None,
                                     help="将完整结果写入 CSV；缺省用 RESULT_FILE")
        argument_parser.add_argument("--demo", action="store_true", help="使用内置面板示例数据")
        return argument_parser

    @classmethod
    def _prepare_run(cls, arguments: argparse.Namespace) -> PreparedRun:
        """把命令行参数与顶部配置区合并为 PreparedRun。

        参数:
            arguments: argparse 解析结果
        返回:
            本次运行的全部输入与输出设置
        """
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
        result_file = (
            arguments.result_file if arguments.result_file is not None else RESULT_FILE
        )

        if arguments.demo:
            column_names = ColumnNames(
                dmu_columns=(),
                input_columns=("资本投入", "劳动投入"),
                desirable_output_columns=("GDP", "财政收入"),
                undesirable_output_columns=("工业废水排放量",),
            )
            return PreparedRun(
                data=DEAData.demo(),
                column_names=column_names,
                returns_to_scale=returns_to_scale,
                score_mode=score_mode,
                efficiency_tolerance=efficiency_tolerance,
                result_file=result_file,
                source_description="内置示例（4 城市 × 3 年面板）",
            )

        data_file = arguments.data_file or DATA_FILE
        if not data_file:
            raise ValueError("未设置数据文件：请修改文件顶部的 DATA_FILE，或使用 --demo")
        data_file = cls._locate_data_file(data_file)
        sheet_selector = arguments.sheet if arguments.sheet is not None else EXCEL_SHEET
        column_names = ColumnNames(
            dmu_columns=tuple(
                arguments.dmu_columns if arguments.dmu_columns is not None
                else DMU_COLUMNS
            ),
            input_columns=tuple(
                arguments.input_columns if arguments.input_columns is not None
                else INPUT_COLUMNS
            ),
            desirable_output_columns=tuple(
                arguments.desirable_output_columns
                if arguments.desirable_output_columns is not None
                else DESIRABLE_OUTPUT_COLUMNS
            ),
            undesirable_output_columns=tuple(
                arguments.undesirable_output_columns
                if arguments.undesirable_output_columns is not None
                else UNDESIRABLE_OUTPUT_COLUMNS
            ),
        )
        data = DEAData.from_file(data_file, sheet_selector, column_names)
        source_description = (
            f"{data_file}（工作表: {sheet_selector}）"
            if data_file.lower().endswith((".xlsx", ".xlsm")) else data_file
        )
        return PreparedRun(
            data=data,
            column_names=column_names,
            returns_to_scale=returns_to_scale,
            score_mode=score_mode,
            efficiency_tolerance=efficiency_tolerance,
            result_file=result_file,
            source_description=source_description,
        )

    @staticmethod
    def _locate_data_file(data_file: str) -> str:
        """定位数据文件路径。

        参数:
            data_file: 用户配置或命令行给出的路径
        返回:
            可读取的文件路径；找不到时抛出带操作提示的 ValueError
        """
        if not os.path.isabs(data_file) and not os.path.exists(data_file):
            alternative_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), data_file
            )
            if os.path.exists(alternative_path):
                data_file = alternative_path
        if not os.path.exists(data_file):
            raise ValueError(
                f"数据文件不存在: {data_file}\n"
                "请修改文件顶部的 DATA_FILE 配置，或先用 --demo 查看内置示例"
            )
        return data_file


if __name__ == "__main__":
    raise SystemExit(CommandLineApplication.run())
