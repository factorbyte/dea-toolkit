#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DEA 公共核心：数据读取与校验、报表与 CSV 辅助、线性规划求解、命令行数据参数。

各模型脚本（super_sbm.py、radial_models.py 等）保留自己的顶部【用户配置区】、
模型类与结果类，只共享本模块中的数据与通用工具。
"""

import argparse
import csv
import os
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.worksheet import Worksheet
from scipy.optimize import OptimizeResult, linprog

EFFICIENCY_TOLERANCE = 1e-6  # 判定 DMU 是否有效的默认容差
SCORE_DECIMALS = 6           # 得分展示与排名比较保留的小数位
MIN_SCALING_FACTOR = 1e-12   # Charnes-Cooper 变换中缩放因子的下限

DEMO_SOURCE_DESCRIPTION = "内置示例（4 城市 × 3 年面板）"


@dataclass(frozen=True)
class ColumnNames:
    """一次运行使用的列名：DMU 标识列、三组指标列与可选的期别/实体/分组列。"""

    dmu_columns: tuple[str, ...] = ()
    input_columns: tuple[str, ...] = ()
    desirable_output_columns: tuple[str, ...] = ()
    undesirable_output_columns: tuple[str, ...] = ()
    intermediate_columns: tuple[str, ...] = ()
    environment_columns: tuple[str, ...] = ()
    period_column: str | None = None
    entity_columns: tuple[str, ...] = ()
    group_column: str | None = None
    good_carry_over_columns: tuple[str, ...] = ()
    bad_carry_over_columns: tuple[str, ...] = ()


DEMO_COLUMN_NAMES = ColumnNames(
    dmu_columns=(),
    input_columns=("资本投入", "劳动投入"),
    desirable_output_columns=("GDP", "财政收入"),
    undesirable_output_columns=("工业废水排放量",),
    intermediate_columns=("工业增加值",),
    environment_columns=("产业结构",),
    period_column="年份",
    entity_columns=("城市代码",),
    group_column="区域",
    good_carry_over_columns=("资本存量",),
)


class DEAData:
    """DMU 数据：名称与投入/期望产出/非期望产出矩阵，负责读取与校验。

    属性:
        dmu_names: DMU 名称（长度 n）
        input_matrix: (m, n) 投入矩阵
        desirable_output_matrix: (g, n) 期望产出矩阵
        undesirable_output_matrix: (b, n) 非期望产出矩阵；没有时为 (0, n)
        intermediate_matrix: (h, n) 中间产品矩阵；没有时为 (0, n)
        environment_matrix: (e, n) 环境变量矩阵；没有时为 (0, n)
        periods: 每个 DMU 的期别（未配置时为空字符串）
        entities: 每个 DMU 的实体标识（未配置时为空字符串）
        groups: 每个 DMU 的分组（未配置时为空字符串）
        good_carry_over_matrix: (c, n) 好结转变量；没有时为 (0, n)
        bad_carry_over_matrix: (c, n) 坏结转变量；没有时为 (0, n)
    """

    def __init__(self, dmu_names: Sequence[str] | None, input_matrix: ArrayLike,
                 desirable_output_matrix: ArrayLike,
                 undesirable_output_matrix: ArrayLike | None = None,
                 periods: Sequence[str] | None = None,
                 entities: Sequence[str] | None = None,
                 groups: Sequence[str] | None = None,
                 good_carry_over_matrix: ArrayLike | None = None,
                 bad_carry_over_matrix: ArrayLike | None = None,
                 intermediate_matrix: ArrayLike | None = None,
                 environment_matrix: ArrayLike | None = None) -> None:
        """构造并校验数据；所有指标须为正数，carry-over/环境变量允许非正。

        参数:
            dmu_names: 长度 n 的 DMU 名称序列，None 时自动生成
            input_matrix: (m, n) 投入矩阵
            desirable_output_matrix: (g, n) 期望产出矩阵
            undesirable_output_matrix: (b, n) 非期望产出矩阵，可为 None 或空
            periods: 每个 DMU 的期别；None 时填充空字符串
            entities: 每个 DMU 的实体标识；None 时填充空字符串
            groups: 每个 DMU 的分组；None 时填充空字符串
            good_carry_over_matrix: (c, n) 好结转变量，可为 None 或空
            bad_carry_over_matrix: (c, n) 坏结转变量，可为 None 或空
            intermediate_matrix: (h, n) 中间产品，可为 None 或空
            environment_matrix: (e, n) 环境变量，可为 None 或空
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
        self.periods = self._validate_labels(periods, n_dmus, "期别")
        self.entities = self._validate_labels(entities, n_dmus, "实体")
        self.groups = self._validate_labels(groups, n_dmus, "分组")
        self.good_carry_over_matrix = self._validate_carry_over_matrix(
            good_carry_over_matrix, "好结转变量", n_dmus
        )
        self.bad_carry_over_matrix = self._validate_carry_over_matrix(
            bad_carry_over_matrix, "坏结转变量", n_dmus
        )
        if intermediate_matrix is None or np.size(intermediate_matrix) == 0:
            self.intermediate_matrix = np.zeros((0, n_dmus))
        else:
            self.intermediate_matrix = self._validate_matrix(
                intermediate_matrix, "中间产品"
            )
            if self.intermediate_matrix.shape[1] != n_dmus:
                raise ValueError(
                    f"中间产品与投入的 DMU 数量不一致: "
                    f"{self.intermediate_matrix.shape[1]} vs {n_dmus}"
                )
        if environment_matrix is None or np.size(environment_matrix) == 0:
            self.environment_matrix = np.zeros((0, n_dmus))
        else:
            environment = np.asarray(environment_matrix, dtype=float)
            if environment.ndim != 2 or environment.shape[1] != n_dmus:
                raise ValueError(
                    f"环境变量矩阵形状必须为 (指标数, {n_dmus})"
                )
            if not np.isfinite(environment).all():
                raise ValueError("环境变量矩阵包含 NaN 或 Inf")
            self.environment_matrix = environment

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
        (dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix,
         periods, entities, groups, good_carry_over_matrix,
         bad_carry_over_matrix, intermediate_matrix,
         environment_matrix) = cls._parse_table(
            column_titles, data_rows, column_names
        )
        return cls(
            dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix,
            periods=periods, entities=entities, groups=groups,
            good_carry_over_matrix=good_carry_over_matrix,
            bad_carry_over_matrix=bad_carry_over_matrix,
            intermediate_matrix=intermediate_matrix,
            environment_matrix=environment_matrix,
        )

    @classmethod
    def demo(cls) -> "DEAData":
        """内置 4 个城市 × 3 年的面板示例数据。

        返回:
            DEAData（2 投入、2 期望产出、1 非期望产出）
        """
        demo_rows = [
            ("110000", 2021, 800, 600, 1000, 300, 120, 3000, 500, 0.52),
            ("110000", 2022, 850, 620, 1080, 320, 110, 3150, 540, 0.54),
            ("110000", 2023, 900, 650, 1170, 345, 100, 3300, 585, 0.56),
            ("120000", 2021, 500, 400, 600, 180, 150, 1800, 300, 0.45),
            ("120000", 2022, 520, 420, 640, 190, 140, 1900, 320, 0.46),
            ("120000", 2023, 550, 440, 690, 205, 130, 2000, 345, 0.47),
            ("310000", 2021, 780, 700, 950, 340, 130, 2900, 475, 0.68),
            ("310000", 2022, 820, 730, 1020, 360, 115, 3050, 510, 0.70),
            ("310000", 2023, 870, 760, 1100, 385, 105, 3200, 550, 0.72),
            ("440100", 2021, 650, 520, 720, 230, 170, 2400, 360, 0.58),
            ("440100", 2022, 690, 545, 780, 250, 160, 2550, 390, 0.60),
            ("440100", 2023, 730, 570, 840, 270, 150, 2700, 420, 0.62),
        ]
        dmu_names = [f"{city_code}-{year}" for city_code, year, *_ in demo_rows]
        periods = [str(row[1]) for row in demo_rows]
        entities = [str(row[0]) for row in demo_rows]
        group_by_city = {"110000": "北部", "120000": "北部", "310000": "南部", "440100": "南部"}
        groups = [group_by_city[row[0]] for row in demo_rows]
        input_matrix = np.array([[row[2], row[3]] for row in demo_rows], dtype=float).T
        desirable_output_matrix = np.array(
            [[row[4], row[5]] for row in demo_rows], dtype=float
        ).T
        undesirable_output_matrix = np.array(
            [[row[6]] for row in demo_rows], dtype=float
        ).T
        good_carry_over_matrix = np.array(
            [[row[7]] for row in demo_rows], dtype=float
        ).T
        intermediate_matrix = np.array(
            [[row[8]] for row in demo_rows], dtype=float
        ).T
        environment_matrix = np.array(
            [[row[9]] for row in demo_rows], dtype=float
        ).T
        return cls(
            dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix,
            periods=periods, entities=entities, groups=groups,
            good_carry_over_matrix=good_carry_over_matrix,
            intermediate_matrix=intermediate_matrix,
            environment_matrix=environment_matrix,
        )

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
                     column_names: ColumnNames) -> tuple[
                         list[str], np.ndarray, np.ndarray, np.ndarray,
                         list[str], list[str], list[str], np.ndarray, np.ndarray,
                         np.ndarray, np.ndarray]:
        """校验列名并解析出 DMU 名称、三组矩阵与面板元数据。

        参数:
            column_titles: 表头列名
            data_rows: 数据行（字符串单元格）
            column_names: DMU 标识列、三组指标列与可选的期别/实体/分组列
        返回:
            (dmu_names, input_matrix, desirable_output_matrix, undesirable_output_matrix,
             periods, entities, groups, good_carry_over_matrix, bad_carry_over_matrix,
             intermediate_matrix, environment_matrix)；未配置对应列时矩阵形状为 (0, n)
        """
        dmu_columns = list(column_names.dmu_columns)
        input_columns = list(column_names.input_columns)
        desirable_output_columns = list(column_names.desirable_output_columns)
        undesirable_output_columns = list(column_names.undesirable_output_columns)
        intermediate_columns = list(column_names.intermediate_columns)
        environment_columns = list(column_names.environment_columns)
        good_carry_over_columns = list(column_names.good_carry_over_columns)
        bad_carry_over_columns = list(column_names.bad_carry_over_columns)
        if not input_columns or not desirable_output_columns:
            raise ValueError(
                "投入列（INPUT_COLUMNS）和期望产出列（DESIRABLE_OUTPUT_COLUMNS）不能为空"
            )

        indicator_columns = (
            input_columns + desirable_output_columns + undesirable_output_columns
            + intermediate_columns + environment_columns
        )
        data_columns = indicator_columns + good_carry_over_columns + bad_carry_over_columns
        duplicate_columns = [name for name, count in Counter(data_columns).items() if count > 1]
        if duplicate_columns:
            raise ValueError(f"指标/结转列名存在重复: {duplicate_columns}")
        missing_columns = [name for name in data_columns if name not in column_titles]
        if missing_columns:
            raise ValueError(f"数据中不存在列: {missing_columns}；可用列: {column_titles}")

        metadata_columns = [
            name for name in (
                [column_names.period_column] if column_names.period_column else []
            ) + list(column_names.entity_columns) + (
                [column_names.group_column] if column_names.group_column else []
            )
        ]
        missing_metadata_columns = [
            name for name in metadata_columns if name not in column_titles
        ]
        if missing_metadata_columns:
            raise ValueError(
                f"期别/实体/分组列不存在: {missing_metadata_columns}；可用列: {column_titles}"
            )
        overlap_metadata_columns = set(metadata_columns) & set(data_columns)
        if overlap_metadata_columns:
            raise ValueError(f"期别/实体/分组列不能与指标/结转列重复: "
                             f"{sorted(overlap_metadata_columns)}")

        if dmu_columns:
            missing_dmu_columns = [name for name in dmu_columns if name not in column_titles]
            if missing_dmu_columns:
                raise ValueError(f"DMU 标识列不存在: {missing_dmu_columns}；可用列: {column_titles}")
            if set(dmu_columns) & set(data_columns):
                raise ValueError("DMU 标识列不能与指标/结转列重复")
            auto_generate_names = False
        elif column_titles[0] not in data_columns:
            dmu_columns = [column_titles[0]]
            auto_generate_names = False
        else:
            auto_generate_names = True

        column_positions = {name: position for position, name in enumerate(column_titles)}
        dmu_names, input_values, desirable_output_values, undesirable_output_values = [], [], [], []
        intermediate_values, environment_values = [], []
        good_carry_over_values, bad_carry_over_values = [], []
        periods, entities, groups = [], [], []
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

            period = ""
            if column_names.period_column:
                period = DEAData._cell_to_text(
                    row[column_positions[column_names.period_column]]
                )
                if not period:
                    raise ValueError(f"数据第 {row_number} 行的期别为空")
            group = ""
            if column_names.group_column:
                group = DEAData._cell_to_text(row[column_positions[column_names.group_column]])
                if not group:
                    raise ValueError(f"数据第 {row_number} 行的分组为空")
            entity_parts = [
                DEAData._cell_to_text(row[column_positions[name]])
                for name in column_names.entity_columns
            ]
            if column_names.entity_columns and any(not part for part in entity_parts):
                raise ValueError(f"数据第 {row_number} 行的实体标识存在空值")
            periods.append(period)
            entities.append("-".join(entity_parts) if entity_parts else "")
            groups.append(group)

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
            intermediate_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in intermediate_columns
            ])
            environment_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in environment_columns
            ])
            good_carry_over_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in good_carry_over_columns
            ])
            bad_carry_over_values.append([
                DEAData._parse_number(row[column_positions[name]], name, row_number)
                for name in bad_carry_over_columns
            ])

        n_dmus = len(dmu_names)
        return (
            dmu_names,
            np.asarray(input_values, dtype=float).T,
            np.asarray(desirable_output_values, dtype=float).T,
            (np.asarray(undesirable_output_values, dtype=float).T if undesirable_output_columns
             else np.zeros((0, n_dmus))),
            periods,
            entities,
            groups,
            (np.asarray(good_carry_over_values, dtype=float).T
             if good_carry_over_columns else np.zeros((0, n_dmus))),
            (np.asarray(bad_carry_over_values, dtype=float).T
             if bad_carry_over_columns else np.zeros((0, n_dmus))),
            (np.asarray(intermediate_values, dtype=float).T
             if intermediate_columns else np.zeros((0, n_dmus))),
            (np.asarray(environment_values, dtype=float).T
             if environment_columns else np.zeros((0, n_dmus))),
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
    def _validate_labels(labels: Sequence[str] | None, n_dmus: int,
                         label: str) -> list[str]:
        """校验期别/实体/分组标签长度；None 时填充空字符串。

        参数:
            labels: 标签序列或 None
            n_dmus: DMU 数量
            label: 错误信息中的标签名称
        返回:
            清理后的字符串列表
        """
        if labels is None:
            return [""] * n_dmus
        cleaned_labels = [str(value).strip() for value in labels]
        if len(cleaned_labels) != n_dmus:
            raise ValueError(f"{label}数量 ({len(cleaned_labels)}) 与数据列数 ({n_dmus}) 不一致")
        return cleaned_labels

    @staticmethod
    def _validate_carry_over_matrix(matrix_values: ArrayLike | None,
                                    matrix_label: str, n_dmus: int) -> np.ndarray:
        """校验结转变量矩阵：形状 (c, n)、有限、非负；None/空返回 (0, n)。

        参数:
            matrix_values: 外部传入的结转矩阵或 None
            matrix_label: 用于错误信息的类别
            n_dmus: DMU 数量
        返回:
            校验后的 float64 二维数组
        """
        if matrix_values is None or np.size(matrix_values) == 0:
            return np.zeros((0, n_dmus))
        matrix = np.asarray(matrix_values, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != n_dmus:
            raise ValueError(
                f"{matrix_label}矩阵形状必须为 (指标数, {n_dmus})"
            )
        if not np.isfinite(matrix).all():
            raise ValueError(f"{matrix_label}矩阵包含 NaN 或 Inf")
        if (matrix < 0).any():
            raise ValueError(f"{matrix_label}不能为负数")
        return matrix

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
            raise ValueError(f"{matrix_label}存在非正数；模型要求全部指标为正数（> 0）")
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


def round_score(score: float) -> float:
    """按 SCORE_DECIMALS 位小数取整，并把 -0.0 归一为 0.0。

    参数:
        score: 原始得分
    返回:
        保留 SCORE_DECIMALS 位小数的浮点数
    """
    rounded_score = round(float(score), SCORE_DECIMALS)
    return 0.0 if rounded_score == 0 else rounded_score


def assign_ranks_with_ties(scores: ArrayLike) -> np.ndarray:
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


def _display_width(text: str) -> int:
    """按终端显示宽度计算字符串长度（中日韩全角字符按 2 计）。

    参数:
        text: 待测文本
    返回:
        显示宽度
    """
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def format_table(table_header: Sequence[str], table_rows: Sequence[Sequence[str]]) -> str:
    """生成等宽文本表格：首列左对齐，其余列右对齐。

    参数:
        table_header: 表头单元格
        table_rows: 数据单元格
    返回:
        多行表格字符串
    """
    all_rows = [list(table_header)] + [list(row) for row in table_rows]
    column_widths = [
        max(_display_width(row[column]) for row in all_rows)
        for column in range(len(table_header))
    ]
    formatted_lines = []
    for row_index, row in enumerate(all_rows):
        cells = []
        for column, cell in enumerate(row):
            padding = " " * (column_widths[column] - _display_width(cell))
            cells.append(cell + padding if column == 0 else padding + cell)
        formatted_lines.append("  ".join(cells))
        if row_index == 0:
            formatted_lines.append("  ".join("-" * width for width in column_widths))
    return "\n".join(formatted_lines)


def write_csv_records(path: str, records: list[dict[str, object]]) -> None:
    """写出 UTF-8-BOM 编码的 CSV，列顺序取首条记录的键顺序。

    参数:
        path: 输出文件路径
        records: 每个 DMU 一条记录
    副作用:
        创建或覆盖 path 指向的文件
    """
    fieldnames = list(records[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def solve_linear_program(objective_coefficients: ArrayLike, *,
                         inequality_matrix: ArrayLike | None = None,
                         inequality_rhs: ArrayLike | None = None,
                         equality_matrix: ArrayLike | None = None,
                         equality_rhs: ArrayLike | None = None,
                         variable_bounds: Sequence[tuple[float | None, float | None]]
                         | None = None,
                         error_context: str,
                         require_success: bool = True) -> OptimizeResult:
    """求解线性规划（HiGHS，固定关闭 presolve）。

    参数:
        objective_coefficients: 目标函数系数
        inequality_matrix/inequality_rhs: 不等式约束 inequality_matrix x <= inequality_rhs
        equality_matrix/equality_rhs: 等式约束 equality_matrix x = equality_rhs
        variable_bounds: 每个变量的 (下界, 上界)；None 表示全部非负
        error_context: 错误信息前缀（含模型名与 DMU 序号）
        require_success: 为 True 时求解失败抛 RuntimeError；
            为 False 时返回结果供调用方判断不可行等状态
    返回:
        scipy OptimizeResult
    """
    variable_count = int(np.size(objective_coefficients))
    bounds = (
        [(0.0, None)] * variable_count if variable_bounds is None
        else list(variable_bounds)
    )
    solution = linprog(
        objective_coefficients,
        A_ub=inequality_matrix, b_ub=inequality_rhs,
        A_eq=equality_matrix, b_eq=equality_rhs,
        bounds=bounds,
        method="highs", options={"presolve": False},
    )
    if require_success and not solution.success:
        raise RuntimeError(f"{error_context}: {solution.message}")
    return solution


@dataclass(frozen=True)
class DataSettings:
    """数据读取的缺省设置，来自各脚本顶部【用户配置区】。"""

    data_file: str
    excel_sheet: int | str | None
    dmu_columns: tuple[str, ...]
    input_columns: tuple[str, ...]
    desirable_output_columns: tuple[str, ...]
    undesirable_output_columns: tuple[str, ...]
    intermediate_columns: tuple[str, ...] = ()
    environment_columns: tuple[str, ...] = ()
    period_column: str | None = None
    entity_columns: tuple[str, ...] = ()
    group_column: str | None = None
    good_carry_over_columns: tuple[str, ...] = ()
    bad_carry_over_columns: tuple[str, ...] = ()
    result_file: str | None = None


@dataclass(frozen=True)
class PreparedData:
    """一次运行的数据部分：已校验数据、列名、输出路径与来源描述。"""

    data: DEAData
    column_names: ColumnNames
    result_file: str | None
    source_description: str


@dataclass(frozen=True)
class DataCommandLine:
    """数据类命令行参数：注册参数、合并配置区、读取并校验数据。"""

    settings: DataSettings
    script_directory: str

    def add_arguments(self, argument_parser: argparse.ArgumentParser) -> None:
        """向模型脚本的参数解析器注册通用数据与输出参数。

        参数:
            argument_parser: 目标 argparse 解析器
        副作用:
            注册参数；缺省值留空，由 prepare 回落到配置区
        """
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
        argument_parser.add_argument("--intermediate-columns", "--intermediates",
                                     nargs="+", metavar="列名", default=None,
                                     help="中间产品列；缺省用 INTERMEDIATE_COLUMNS")
        argument_parser.add_argument("--environment-columns", "--environments",
                                     nargs="+", metavar="列名", default=None,
                                     help="环境变量列；缺省用 ENVIRONMENT_COLUMNS")
        argument_parser.add_argument("--period-column", metavar="列名", default=None,
                                     help="期别列；缺省用 PERIOD_COLUMN")
        argument_parser.add_argument("--entity-columns", nargs="+", metavar="列名",
                                     default=None,
                                     help="实体标识列；缺省用 ENTITY_COLUMNS")
        argument_parser.add_argument("--group-column", metavar="列名", default=None,
                                     help="分组列；缺省用 GROUP_COLUMN")
        argument_parser.add_argument("--good-carry-over-columns", nargs="+",
                                     metavar="列名", default=None,
                                     help="好结转变量列；缺省用 GOOD_CARRY_OVER_COLUMNS")
        argument_parser.add_argument("--bad-carry-over-columns", nargs="+",
                                     metavar="列名", default=None,
                                     help="坏结转变量列；缺省用 BAD_CARRY_OVER_COLUMNS")
        argument_parser.add_argument("--result-file", "--out", metavar="文件", default=None,
                                     help="将完整结果写入 CSV；缺省用 RESULT_FILE")
        argument_parser.add_argument("--demo", action="store_true", help="使用内置面板示例数据")

    def prepare(self, arguments: argparse.Namespace) -> PreparedData:
        """合并命令行参数与顶部配置区，读取并校验数据。

        参数:
            arguments: argparse 解析结果（须含 add_arguments 注册的字段）
        返回:
            PreparedData
        """
        result_file = (
            arguments.result_file if arguments.result_file is not None
            else self.settings.result_file
        )
        if arguments.demo:
            return PreparedData(
                data=DEAData.demo(),
                column_names=DEMO_COLUMN_NAMES,
                result_file=result_file,
                source_description=DEMO_SOURCE_DESCRIPTION,
            )

        data_file = arguments.data_file or self.settings.data_file
        if not data_file:
            raise ValueError("未设置数据文件：请修改文件顶部的 DATA_FILE，或使用 --demo")
        data_file = self._locate_data_file(data_file)
        sheet_selector = (
            arguments.sheet if arguments.sheet is not None else self.settings.excel_sheet
        )
        column_names = ColumnNames(
            dmu_columns=tuple(
                arguments.dmu_columns if arguments.dmu_columns is not None
                else self.settings.dmu_columns
            ),
            input_columns=tuple(
                arguments.input_columns if arguments.input_columns is not None
                else self.settings.input_columns
            ),
            desirable_output_columns=tuple(
                arguments.desirable_output_columns
                if arguments.desirable_output_columns is not None
                else self.settings.desirable_output_columns
            ),
            undesirable_output_columns=tuple(
                arguments.undesirable_output_columns
                if arguments.undesirable_output_columns is not None
                else self.settings.undesirable_output_columns
            ),
            intermediate_columns=tuple(
                arguments.intermediate_columns
                if arguments.intermediate_columns is not None
                else self.settings.intermediate_columns
            ),
            environment_columns=tuple(
                arguments.environment_columns
                if arguments.environment_columns is not None
                else self.settings.environment_columns
            ),
            period_column=(
                arguments.period_column if arguments.period_column is not None
                else self.settings.period_column
            ),
            entity_columns=tuple(
                arguments.entity_columns if arguments.entity_columns is not None
                else self.settings.entity_columns
            ),
            group_column=(
                arguments.group_column if arguments.group_column is not None
                else self.settings.group_column
            ),
            good_carry_over_columns=tuple(
                arguments.good_carry_over_columns
                if arguments.good_carry_over_columns is not None
                else self.settings.good_carry_over_columns
            ),
            bad_carry_over_columns=tuple(
                arguments.bad_carry_over_columns
                if arguments.bad_carry_over_columns is not None
                else self.settings.bad_carry_over_columns
            ),
        )
        data = DEAData.from_file(data_file, sheet_selector, column_names)
        source_description = (
            f"{data_file}（工作表: {sheet_selector}）"
            if data_file.lower().endswith((".xlsx", ".xlsm")) else data_file
        )
        return PreparedData(
            data=data,
            column_names=column_names,
            result_file=result_file,
            source_description=source_description,
        )

    def _locate_data_file(self, data_file: str) -> str:
        """定位数据文件路径。

        参数:
            data_file: 用户配置或命令行给出的路径
        返回:
            可读取的文件路径；找不到时抛出带操作提示的 ValueError
        """
        if not os.path.isabs(data_file) and not os.path.exists(data_file):
            alternative_path = os.path.join(self.script_directory, data_file)
            if os.path.exists(alternative_path):
                data_file = alternative_path
        if not os.path.exists(data_file):
            raise ValueError(
                f"数据文件不存在: {data_file}\n"
                "请修改文件顶部的 DATA_FILE 配置，或先用 --demo 查看内置示例"
            )
        return data_file
