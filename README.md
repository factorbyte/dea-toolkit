# dea-toolkit

数据包络分析（DEA）脚本集。当前包含非导向超效率 SBM，后续会继续补充其他 DEA 模型与示例数据。

## 当前功能

`super_sbm.py` 实现标准 SBM（Tone 2001）与超效率 SBM（Tone 2002）的两阶段计算：

- 规模报酬：`crs`（不变）/ `vrs`（可变）
- 评分口径：`super`（有效单元得分可超过 1）/ `standard`（得分上限为 1）
- 数据：CSV / Excel（.xlsx / .xlsm），首行为表头
- 变量：投入、期望产出、非期望产出（按投入方向处理）
- 面板数据：DMU 可用多列自动拼接，如“城市代码-年份”
- 输出：控制台报表，可选导出 CSV（得分、排名、投入冗余、期望产出不足、非期望产出冗余）

## 安装

要求 Python ≥ 3.11：

```bash
python -m pip install -r requirements.txt
```

依赖：numpy、scipy、openpyxl。

## 使用

1. 修改 `super_sbm.py` 顶部【用户配置区】的 `DATA_FILE`、`DMU_COLUMNS`、`INPUT_COLUMNS`、`DESIRABLE_OUTPUT_COLUMNS`、`UNDESIRABLE_OUTPUT_COLUMNS` 等，然后运行：

```bash
python super_sbm.py
```

2. 运行内置示例：

```bash
python super_sbm.py --demo
```

3. 命令行覆盖示例（完整参数见 `python super_sbm.py --help`）：

```bash
python super_sbm.py sample_data.csv \
  --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 \
  --desirable-output-columns GDP 财政收入 \
  --undesirable-output-columns 工业废水排放量 \
  --returns-to-scale crs \
  --score-mode super \
  --result-file dea_results.csv
```

旧短选项（`--dmu-cols`、`--inputs`、`--outputs`、`--bad-outputs`、`--rts`、`--mode`、`--tol`、`--out`）保留为别名。

## 数据示例

`sample_data.csv` 为 4 个城市 × 3 年的面板示例：

```csv
城市代码,年份,资本投入,劳动投入,GDP,财政收入,工业废水排放量
110000,2021,800,600,1000,300,120
...
```

SBM 要求所有指标为正数；非期望产出为 0 时需先处理（例如替换为很小的正数，或改用其他模型）。

## 说明

- 非期望产出按“投入方向”并入投入块（越少越好），以保证超效率阶段排序一致。
- 标准 SBM 有效单元的得分为 1；超效率阶段对有效单元给出 ≥ 1 的得分，得分等于 1 表示未能进一步区分。
- 当前为单脚本项目，后续增加模型时再按需要拆分模块。

## 后续

计划补充其他 DEA 模型、变体与示例数据。
