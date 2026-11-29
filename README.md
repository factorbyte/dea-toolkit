# dea-toolkit

数据包络分析（DEA）脚本集。采用“共享核心 + 分族脚本”的组织方式：`dea_core.py` 提供数据读取、校验、报表与线性规划公共工具，每个模型族一个可独立运行的脚本。

## 当前功能

### `super_sbm.py`：标准 SBM 与超效率 SBM

实现标准 SBM（Tone 2001）与超效率 SBM（Tone 2002）的两阶段计算：

- 规模报酬：`crs`（不变）/ `vrs`（可变）
- 评分口径：`super`（有效单元得分可超过 1）/ `standard`（得分上限为 1）
- 数据：CSV / Excel（.xlsx / .xlsm），首行为表头
- 变量：投入、期望产出、非期望产出（按投入方向处理）
- 面板数据：DMU 可用多列自动拼接，如“城市代码-年份”
- 输出：控制台报表，可选导出 CSV（得分、排名、投入冗余、期望产出不足、非期望产出冗余）

### `radial_models.py`：CCR / BCC 径向模型

- 规模报酬：`crs`（CCR）/ `vrs`（BCC）
- 导向：`input`（投入导向）/ `output`（产出导向）
- 评分口径：`super` / `standard`
- 得分统一为“越大越好”；产出导向原始值为 φ，得分为 1/φ
- VRS 径向超效率可能不可行：超效率列留空、最终得分按 1.0 处理并给出提示
- 非期望产出按投入方向并入投入块
- 数据读取、报表与 CSV 导出能力与 SBM 脚本一致

## 项目结构

```
dea-toolkit/
├── dea_core.py          # 公共核心：数据读取/校验、报表/CSV、LP 求解、CLI 数据参数
├── super_sbm.py         # 标准 SBM / 超效率 SBM
├── radial_models.py     # CCR / BCC 径向模型
├── sample_data.csv      # 4 城市 × 3 年面板示例
├── requirements.txt
└── tests/
    ├── generate_goldens.py   # 重新生成 super_sbm 输出基线（手动运行）
    ├── golden/               # golden 基线输出
    ├── test_core.py
    ├── test_super_sbm_compat.py
    └── test_radial_models.py
```

## 安装

要求 Python ≥ 3.11：

```bash
python -m pip install -r requirements.txt
```

依赖：numpy、scipy、openpyxl。

## 使用

1. 修改脚本顶部【用户配置区】的 `DATA_FILE`、`DMU_COLUMNS`、`INPUT_COLUMNS`、`DESIRABLE_OUTPUT_COLUMNS`、`UNDESIRABLE_OUTPUT_COLUMNS` 等，然后运行：

```bash
python super_sbm.py
python radial_models.py
```

径向模型另有 `ORIENTATION`（`input` / `output`）与 `RETURNS_TO_SCALE`（`crs` / `vrs`）。

2. 运行内置示例：

```bash
python super_sbm.py --demo
python radial_models.py --demo --orientation output --returns-to-scale vrs
```

3. 命令行覆盖示例（完整参数见各脚本 `--help`）：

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

```bash
python radial_models.py sample_data.csv \
  --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 \
  --desirable-output-columns GDP 财政收入 \
  --undesirable-output-columns 工业废水排放量 \
  --orientation input \
  --returns-to-scale crs \
  --score-mode super \
  --result-file radial_results.csv
```

两个脚本的数据参数一致：`--dmu-columns`、`--input-columns`、`--desirable-output-columns`、`--undesirable-output-columns`、`--sheet`、`--result-file`、`--demo`；SBM 另有 `--returns-to-scale/--rts`、`--score-mode/--mode`、`--tolerance/--tol`；径向模型另有 `--orientation/--orient`。旧短选项（`--dmu-cols`、`--inputs`、`--outputs`、`--bad-outputs`、`--rts`、`--mode`、`--tol`、`--out`）保留为别名。

4. 运行测试：

```bash
python -m unittest discover -s tests -v
```

`tests/golden/` 保存 `super_sbm.py` 的既有输出基线；只有确认输出应当变化时，才手动运行 `python tests/generate_goldens.py` 更新基线。

## 数据示例

`sample_data.csv` 为 4 个城市 × 3 年的面板示例：

```csv
城市代码,年份,资本投入,劳动投入,GDP,财政收入,工业废水排放量
110000,2021,800,600,1000,300,120
...
```

SBM 与径向模型都要求所有指标为正数；非期望产出为 0 时需先处理（例如替换为很小的正数，或改用其他模型）。

## 说明

- 非期望产出按“投入方向”并入投入块（越少越好），以保证超效率阶段排序一致；严格非期望产出模型计划在环境模型阶段加入。
- 标准得分 ≤ 1；超效率阶段对有效单元给出 ≥ 1 的得分，得分等于 1 表示未能进一步区分。
- VRS 径向超效率可能不可行（有效单元在剔除自身后无可行参考组合），此时超效率列留空并提示。
- 公共逻辑集中在 `dea_core.py`；新增模型时复用其中的数据读取、报表与 LP 工具，模型数学留在各自脚本。

## 模型路线图

| 阶段 | 方法 | 脚本 | 状态 |
| --- | --- | --- | --- |
| 已完成 | 标准 SBM、超效率 SBM | `super_sbm.py` | 已实现 |
| 已完成 | CCR、BCC 径向模型 | `radial_models.py` | 已实现 |
| 阶段 2 | Additive、ERM、RAM、DDF、加权 SBM | `nonradial_models.py` | 计划中 |
| 阶段 3 | 交叉效率、Context-dependent、Bootstrap | 各自脚本 | 计划中 |
| 阶段 4 | 严格非期望产出 SBM、Malmquist/ML、共同前沿、弱可处置 DDF | `undesirable_sbm.py` 等 | 计划中 |
| 阶段 5 | 窗口分析、动态 SBM、全局 Malmquist | `window_analysis.py` 等 | 计划中 |
| 阶段 6 | 两阶段 / 网络 DEA | `network_dea.py` | 计划中 |
| 阶段 7+ | 三阶段 DEA、权重约束、By-production、Min-max SBM、模糊/随机/区间 DEA、Inverse DEA、DEA-Tobit | 待定 | 计划中 |
