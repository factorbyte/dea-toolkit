# dea-toolkit

数据包络分析（DEA）脚本集。采用“共享核心 + 分族脚本”的组织方式：`dea_core.py` 提供数据读取、校验、报表与线性规划公共工具，每个模型族一个可独立运行的脚本。

## 当前功能

### `super_sbm.py`：标准 SBM、超效率 SBM 与加权 SBM

实现标准 SBM（Tone 2001）与超效率 SBM（Tone 2002）的两阶段计算：

- 规模报酬：`crs`（不变）/ `vrs`（可变）
- 评分口径：`super`（有效单元得分可超过 1）/ `standard`（得分上限为 1）
- 加权 SBM：通过 `INPUT_WEIGHTS` / `OUTPUT_WEIGHTS` 指定指标权重，按组归一化到和为 1；不指定即等权
- 数据：CSV / Excel（.xlsx / .xlsm），首行为表头
- 变量：投入、期望产出、非期望产出（按投入方向处理）
- 面板数据：DMU 可用多列自动拼接，如“城市代码-年份”
- 输出：控制台报表，可选导出 CSV（得分、排名、投入冗余、期望产出不足、非期望产出冗余）

非导向标准 SBM 的得分公式与增强 Russell 测度（ERM）相同，因此 `--score-mode standard` 得到的就是 ERM 得分，未另建重复脚本。

### `radial_models.py`：CCR / BCC 径向模型

- 规模报酬：`crs`（CCR）/ `vrs`（BCC）
- 导向：`input`（投入导向）/ `output`（产出导向）
- 评分口径：`super` / `standard`
- 得分统一为“越大越好”；产出导向原始值为 φ，得分为 1/φ
- VRS 径向超效率可能不可行：超效率列留空、最终得分按 1.0 处理并给出提示
- 非期望产出按投入方向并入投入块
- 数据读取、报表与 CSV 导出能力与 SBM 脚本一致

### `additive_models.py`：Additive / RAM

- `additive`：加性模型，报告松弛和目标值（0 为有效），排名按目标值升序；不提供 0-1 得分
- `ram`：范围调整测度，以指标极差的倒数为权重，给出 0-1 的 RAM 得分与加权松弛和
- RAM 要求 `vrs`；Additive 支持 `crs` / `vrs`
- 非期望产出按投入方向并入投入块；零极差指标会自动从 RAM 权重中剔除并提示

### `directional_distance.py`：方向距离函数（DDF）

- 方向模式：`proportional`（g_x = x_o, g_y = y_o，尺度不变）/ `unit`（各指标方向为 1）
- 规模报酬：`crs` / `vrs`
- 报告 β（0 为有效，越大越无效）与投影松弛，排名按 β 升序；DDF 不提供 0-1 得分
- 非期望产出按投入方向并入投入块，β 同时缩减非期望产出

### `cross_efficiency.py`：交叉效率

- CCR 乘数型自评效率 + Doyle-Green 二级目标（`aggressive` 进取型 / `benevolent` 仁慈型）
- 输出完整的交叉效率矩阵、每列均值（含自评）与排名
- 可分别导出交叉效率均值 CSV 与矩阵长表 CSV

### `context_dependent_dea.py`：Context-dependent DEA

- 输出导向径向 DEA 逐层剔除有效单元，得到第 1 层、第 2 层……
- 吸引力 A：相对更差层（l+d）；进步 P：相对更好层（l-d）；`COMPARISON_DISTANCE` 可设层间距
- 规模报酬：`crs`（Seiford-Zhu 原始设定）/ `vrs`
- 边界层或不可行时 A/P 留空

### `bootstrap_dea.py`：Simar-Wilson Bootstrap DEA

- 输入导向径向 DEA 的同质平滑 bootstrap（反射、方差校正、伪数据重估）
- 输出原始得分、bootstrap 偏差、偏差校正得分、标准误与百分位置信区间
- `BOOTSTRAP_REPETITIONS`、`CONFIDENCE_LEVEL`、`RANDOM_SEED`、`SMOOTHING_BANDWIDTH` 可配置
- 默认带宽使用 Silverman 经验规则；不处理环境变量或异质前沿

### `undesirable_sbm.py`：严格非期望产出 SBM

- Tone 2003 非导向 SBM：非期望产出作为“越少越好”的产出进入分母
- 与 `super_sbm.py` 把非期望产出并入投入块的简化处理不同
- 支持 `crs` / `vrs`；输出投入冗余、期望产出不足、非期望产出冗余

### `weak_disposability_ddf.py`：弱可处置性 DDF

- 方向 g=(x, y, b)：同时收缩投入、扩张期望产出、缩减非期望产出
- 非期望产出使用等式弱可处置约束，不能自由处置减少
- 支持 `crs` / `vrs`；报告 β 与投影松弛

### `meta_frontier.py`：共同前沿

- 分组前沿与共同前沿的投入导向径向效率
- 技术落差比 `TGR = 共同前沿效率 / 组前沿效率`
- 需要分组列（如 `区域`）；支持 `crs` / `vrs`

### `malmquist_index.py`：Malmquist / Malmquist-Luenberger

- 平衡面板的相邻期或全局前沿生产率指数；要求期别列与实体列
- `malmquist`：输出导向径向距离函数，不纳入非期望产出
- `ml`：方向 g=(y, -b) 的 DDF，同时扩张期望产出、缩减非期望产出
- `FRONTIER_MODE`：`adjacent`（相邻期）或 `global`（全局前沿）
- 输出 M/ML、EC、TC；混合期 LP 不可行时留空

### `window_analysis.py`：窗口分析

- 滑动宽度为 `WINDOW_WIDTH` 的期别窗口，在每个窗口内做投入导向径向 DEA
- 同一实体-期别观测跨窗口取平均，输出平均得分、参与窗口数与排名
- 支持 `crs` / `vrs`；非期望产出按投入方向并入投入块

### `dynamic_sbm.py`：动态 SBM（Tone–Tsutsui 2010）

- 跨期非导向 SBM，结转变量按“好结转（越多越好）/坏结转（越少越好）”处理
- 连续性与跨期松弛在同一个 LP 中求解，输出综合得分与各期得分
- 要求平衡面板，结转变量须为正数；当前期非期望产出按投入方向处理

### `two_stage_dea.py`：串行两阶段网络 DEA

- Kao–Hwang 合作式乘数模型：阶段 1 投入 → 中间产品 → 阶段 2 最终产出
- 整体效率 = 阶段 1 效率 × 阶段 2 效率；整体效率固定后最大化阶段 1 得到分解
- 中间产品使用共同乘数连接两个阶段
- 当前为 CRS 串行模型，不包含共享投入、阶段 2 额外投入与非期望产出

### `three_stage_dea.py`：三阶段 DEA（DEA + SFA + DEA）

- 阶段 1：投入导向径向 DEA，提取投入总松弛
- 阶段 2：对每个投入松弛做半正态 SFA，分解环境效应、统计噪声与管理无效率
- 阶段 3：将投入向上调整到最差环境/运气后重跑 DEA，得到管理效率
- 需要环境变量列；支持 `crs` / `vrs`

### `inverse_dea.py`：Inverse DEA

- 给定目标产出倍数 f，求每个 DMU 的最小比例投入 α
- 所需投入 = α × 原投入；当前为比例投入反推，不是逐项非比例模型
- 支持 `crs` / `vrs`；不处理非期望产出

### `dea_tobit.py`：DEA-Tobit

- 第一阶段投入导向径向 DEA；第二阶段以效率为因变量、环境变量为自变量做上限 1 的 Tobit MLE
- 输出系数、数值 Hessian 标准误、z 值与 p 值
- 需要环境变量列；支持 `crs` / `vrs`

### `weight_restricted_dea.py`：权重约束 CCR

- 以第一项指标为基准设定投入/产出权重比例上下界（Assurance Region）
- 当前为 CRS 乘数模型；不处理非期望产出

### `by_production.py`：By-production（简化）

- T1：全部投入 → 期望产出的运营效率
- T2（简化）：污染性投入不扩张约束下最小化非期望产出比率
- 综合效率 = (运营效率 + 环境效率) / 2；污染性投入由配置区指定

### `interval_dea.py`：区间 / 模糊 DEA

- 按相对不确定度构造投入产出区间：`x ∈ [x(1−p), x(1+p)]`，产出同理
- 下界：自身取最差端点、参考集取最好端点；上界相反；中心为原始数据径向效率
- `MODE="fuzzy"` 使用三角模糊数的 α=0 支撑区间与 α=1 中心
- VRS 端点 LP 可能不可行（最好情形产出超出参考集凸包），此时区间留空并在备注提示
- 排名按区间中点；非期望产出按投入方向并入投入块

### `stochastic_dea.py`：随机 DEA（蒙特卡洛）

- 每次情景给所有投入/产出乘以独立乘性因子，因子服从中位数 1 的对数正态分布
- 重复模拟后汇总均值、标准差、P5/P50/P95 与有效概率（θ ≥ 1 − 容差的情景占比）
- `SIGMA=0` 时退化为确定性径向效率；固定 `RANDOM_SEED` 可复现
- 排名按均值效率；非期望产出按投入方向并入投入块并参与扰动

## 项目结构

```
dea-toolkit/
├── dea_core.py               # 公共核心：数据读取/校验、报表/CSV、线性规划、命令行数据参数
├── super_sbm.py              # 标准 / 超效率 / 加权 SBM（标准模式即 ERM）
├── radial_models.py          # CCR / BCC 径向模型
├── additive_models.py        # Additive / RAM
├── directional_distance.py   # 方向距离函数（DDF）
├── cross_efficiency.py       # 交叉效率（Doyle-Green 二级目标）
├── context_dependent_dea.py  # Context-dependent DEA（分层、吸引力/进步）
├── bootstrap_dea.py          # Simar-Wilson Bootstrap DEA
├── undesirable_sbm.py        # 严格非期望产出 SBM（Tone 2003）
├── weak_disposability_ddf.py # 弱可处置性 DDF
├── meta_frontier.py          # 共同前沿与 TGR
├── malmquist_index.py        # Malmquist / Malmquist-Luenberger
├── window_analysis.py        # 窗口分析
├── dynamic_sbm.py            # Tone-Tsutsui 动态 SBM
├── two_stage_dea.py          # 串行两阶段网络 DEA
├── three_stage_dea.py        # 三阶段 DEA（DEA + SFA 调整）
├── inverse_dea.py            # Inverse DEA
├── dea_tobit.py              # DEA-Tobit
├── weight_restricted_dea.py  # 权重约束 CCR
├── by_production.py          # By-production（简化）
├── interval_dea.py           # 区间 / 模糊 DEA
├── stochastic_dea.py         # 随机 DEA（蒙特卡洛）
├── sample_data.csv           # 4 城市 × 3 年面板示例（仓库示例，不打入 PyPI 包）
├── pyproject.toml            # PyPI 打包与 dea-* 命令行入口
├── LICENSE                   # MIT
├── requirements.txt
└── tests/
    ├── generate_goldens.py       # 重新生成 super_sbm 输出基线（手动运行）
    ├── golden/                   # golden 基线输出
    ├── test_core.py
    ├── test_super_sbm_compat.py
    ├── test_radial_models.py
    ├── test_weighted_sbm.py
    ├── test_additive_models.py
    ├── test_directional_distance.py
    ├── test_cross_efficiency.py
    ├── test_context_dependent_dea.py
    ├── test_bootstrap_dea.py
    ├── test_undesirable_sbm.py
    ├── test_weak_disposability_ddf.py
    ├── test_meta_frontier.py
    ├── test_malmquist_index.py
    ├── test_window_analysis.py
    ├── test_dynamic_sbm.py
    ├── test_two_stage_dea.py
    ├── test_three_stage_dea.py
    ├── test_inverse_dea.py
    ├── test_dea_tobit.py
    ├── test_weight_restricted_dea.py
    ├── test_by_production.py
    ├── test_interval_dea.py
    └── test_stochastic_dea.py
```

## 安装

要求 Python ≥ 3.11。

### 从 PyPI 安装

```bash
pip install dea-toolkit
```

每个模型对应一个 `dea-*` 命令，参数与原脚本一致；`--help` 查看完整选项：

```text
dea-super-sbm         super_sbm.py          标准 / 超效率 / 加权 SBM
dea-radial            radial_models.py      CCR / BCC 径向模型
dea-additive          additive_models.py    Additive / RAM
dea-ddf               directional_distance.py  方向距离函数
dea-cross-efficiency  cross_efficiency.py   交叉效率
dea-context-dependent context_dependent_dea.py  Context-dependent DEA
dea-bootstrap         bootstrap_dea.py      Simar-Wilson Bootstrap
dea-undesirable-sbm   undesirable_sbm.py    严格非期望产出 SBM
dea-weak-ddf          weak_disposability_ddf.py  弱可处置性 DDF
dea-meta-frontier     meta_frontier.py      共同前沿
dea-malmquist         malmquist_index.py    Malmquist / ML
dea-window            window_analysis.py    窗口分析
dea-dynamic-sbm       dynamic_sbm.py        动态 SBM
dea-two-stage         two_stage_dea.py      串行两阶段网络 DEA
dea-three-stage       three_stage_dea.py    三阶段 DEA
dea-inverse           inverse_dea.py        Inverse DEA
dea-tobit             dea_tobit.py          DEA-Tobit
dea-weight-restricted weight_restricted_dea.py  权重约束 CCR
dea-by-production     by_production.py      By-production
dea-interval          interval_dea.py       区间 / 模糊 DEA
dea-stochastic        stochastic_dea.py     随机 DEA
```

例如：

```bash
dea-super-sbm --demo
dea-interval --demo --mode fuzzy --uncertainty 0.1
dea-super-sbm path/to/data.csv --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 --desirable-output-columns GDP 财政收入
```

PyPI 的 wheel **不包含** `sample_data.csv`。安装包用户请先用 `--demo` 查看内置示例，
或把数据文件路径作为第一个位置参数传入。仓库检出中仍保留该文件，可直接使用。

### 从源码安装

```bash
python -m pip install -r requirements.txt
# 或者安装为可编辑包，获得 dea-* 命令
python -m pip install -e .
```

依赖：numpy、scipy、openpyxl。

## 使用

1. 修改脚本【用户配置区】中的 `DATA_FILE`、`DMU_COLUMNS`、`INPUT_COLUMNS`、`DESIRABLE_OUTPUT_COLUMNS`、`UNDESIRABLE_OUTPUT_COLUMNS` 等，然后运行：

```bash
python super_sbm.py
python radial_models.py
python additive_models.py
python directional_distance.py
python cross_efficiency.py
python context_dependent_dea.py
python bootstrap_dea.py
python undesirable_sbm.py
python weak_disposability_ddf.py
python meta_frontier.py
python malmquist_index.py
python window_analysis.py
python dynamic_sbm.py
python two_stage_dea.py
python three_stage_dea.py
python inverse_dea.py
python dea_tobit.py
python weight_restricted_dea.py
python by_production.py
python interval_dea.py
python stochastic_dea.py
```

径向模型另有 `ORIENTATION`（`input` / `output`）与 `RETURNS_TO_SCALE`（`crs` / `vrs`）；SBM 另有 `INPUT_WEIGHTS` / `OUTPUT_WEIGHTS`；加性族另有 `MODEL`（`additive` / `ram`）与 `RETURNS_TO_SCALE`；DDF 另有 `DIRECTION_MODE`（`proportional` / `unit`）与 `RETURNS_TO_SCALE`；交叉效率另有 `SECONDARY_OBJECTIVE` 与 `MATRIX_FILE`；Context-dependent 另有 `COMPARISON_DISTANCE` 与 `RETURNS_TO_SCALE`；Bootstrap 另有 `BOOTSTRAP_REPETITIONS`、`CONFIDENCE_LEVEL`、`RANDOM_SEED`、`SMOOTHING_BANDWIDTH`；环境/面板脚本另有 `GROUP_COLUMN`、`PERIOD_COLUMN`、`ENTITY_COLUMNS`、`INDEX_TYPE`、`FRONTIER_MODE`、`WINDOW_WIDTH`、`GOOD_CARRY_OVER_COLUMNS`、`BAD_CARRY_OVER_COLUMNS`、`INTERMEDIATE_COLUMNS` 等。

2. 运行内置示例：

```bash
python super_sbm.py --demo
python radial_models.py --demo --orientation output --returns-to-scale vrs
python additive_models.py --demo --model ram
python directional_distance.py --demo --direction proportional
python cross_efficiency.py --demo --objective benevolent
python context_dependent_dea.py --demo --distance 2
python bootstrap_dea.py --demo --repetitions 50
python undesirable_sbm.py --demo
python weak_disposability_ddf.py --demo
python meta_frontier.py --demo
python malmquist_index.py --demo
python window_analysis.py --demo --window 2
python dynamic_sbm.py --demo
python two_stage_dea.py --demo
python three_stage_dea.py --demo
python inverse_dea.py --demo --factor 1.1
python dea_tobit.py --demo
python weight_restricted_dea.py --demo
python by_production.py --demo
python interval_dea.py --demo --uncertainty 0.05
python stochastic_dea.py --demo --sigma 0.1 --simulations 500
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

```bash
python additive_models.py sample_data.csv \
  --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 \
  --desirable-output-columns GDP 财政收入 \
  --undesirable-output-columns 工业废水排放量 \
  --model ram \
  --returns-to-scale vrs \
  --result-file ram_results.csv
```

```bash
python directional_distance.py sample_data.csv \
  --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 \
  --desirable-output-columns GDP 财政收入 \
  --undesirable-output-columns 工业废水排放量 \
  --direction proportional \
  --returns-to-scale crs \
  --result-file ddf_results.csv
```

加权 SBM 示例（投入块权重顺序为投入列 + 非期望产出列）：

```bash
python super_sbm.py sample_data.csv \
  --dmu-columns 城市代码 年份 \
  --input-columns 资本投入 劳动投入 \
  --desirable-output-columns GDP 财政收入 \
  --undesirable-output-columns 工业废水排放量 \
  --input-weights 2 1 1 \
  --output-weights 1 1 \
  --result-file weighted_sbm_results.csv
```

阶段三脚本的快速示例（内置演示数据）：

```bash
python cross_efficiency.py --demo --objective benevolent --matrix-file cross_matrix.csv
python context_dependent_dea.py --demo --distance 2 --returns-to-scale crs
python bootstrap_dea.py --demo --repetitions 50 --seed 42 --confidence 0.95
```

阶段四环境/面板脚本的快速示例：

```bash
python undesirable_sbm.py --demo --returns-to-scale vrs
python weak_disposability_ddf.py --demo --returns-to-scale vrs
python meta_frontier.py --demo --returns-to-scale crs
python malmquist_index.py --demo --index ml --returns-to-scale crs
```

阶段五面板脚本的快速示例：

```bash
python window_analysis.py --demo --window 2 --returns-to-scale crs
python dynamic_sbm.py --demo --returns-to-scale crs
python malmquist_index.py --demo --index ml --frontier global
```

阶段六网络脚本的快速示例：

```bash
python two_stage_dea.py --demo
```

阶段七进阶脚本的快速示例：

```bash
python three_stage_dea.py --demo --returns-to-scale vrs
python inverse_dea.py --demo --factor 1.1
python dea_tobit.py --demo
python weight_restricted_dea.py --demo
python by_production.py --demo
python interval_dea.py --demo --mode fuzzy --uncertainty 0.1
python stochastic_dea.py --demo --sigma 0.1 --simulations 500 --seed 7
```

所有脚本的数据参数一致：`--dmu-columns`、`--input-columns`、`--desirable-output-columns`、`--undesirable-output-columns`、`--sheet`、`--result-file`、`--demo`；面板/网络/进阶脚本另支持 `--period-column`、`--entity-columns`、`--group-column`、`--good-carry-over-columns`、`--bad-carry-over-columns`、`--intermediate-columns`、`--environment-columns`。SBM 另有 `--returns-to-scale/--rts`、`--score-mode/--mode`、`--tolerance/--tol`、`--input-weights`、`--output-weights`；径向模型另有 `--orientation/--orient`；加性族另有 `--model`；DDF 另有 `--direction`；交叉效率另有 `--objective`、`--matrix-file`；Context-dependent 另有 `--distance`；Bootstrap 另有 `--repetitions`、`--confidence`、`--seed`、`--bandwidth`；Malmquist 另有 `--index`、`--frontier`；窗口分析另有 `--window`；Inverse DEA 另有 `--factor`；Tobit 另有 `--censor-limit`；By-production 另有 `--polluting-input-columns`；区间/模糊 DEA 另有 `--mode`、`--uncertainty`；随机 DEA 另有 `--sigma`、`--simulations`、`--seed`；权重约束模型的上下界在配置区 `INPUT_WEIGHT_BOUNDS`、`OUTPUT_WEIGHT_BOUNDS` 中设置。旧短选项（`--dmu-cols`、`--inputs`、`--outputs`、`--bad-outputs`、`--rts`、`--mode`、`--tol`、`--out`）保留为别名。

4. 运行测试：

```bash
python -m unittest discover -s tests -v
```

当前共 147 项测试。`tests/golden/` 保存 `super_sbm.py` 的既有输出基线；只有确认输出应当变化时，才手动运行 `python tests/generate_goldens.py` 更新基线。

## 数据示例

`sample_data.csv` 为 4 个城市 × 3 年的面板示例：

```csv
城市代码,年份,区域,资本投入,劳动投入,GDP,财政收入,工业废水排放量,资本存量,工业增加值,产业结构
110000,2021,北部,800,600,1000,300,120,3000,500,0.52
...
```

`区域` 列用于共同前沿/分组分析；`资本存量` 用作动态 SBM 的好结转变量；`工业增加值` 用作两阶段网络 DEA 的中间产品；`产业结构` 用作三阶段 DEA/DEA-Tobit 的环境变量；Malmquist 需要 `年份` 与 `城市代码` 作为期别/实体列。

当前所有脚本都要求指标为正数；非期望产出为 0 时需先处理（例如替换为很小的正数，或改用其他模型）。

## 说明

- 多数脚本把非期望产出按“投入方向”并入投入块；严格非期望产出模型在 `undesirable_sbm.py` 中把非期望产出作为“越少越好的产出”处理。
- 标准得分 ≤ 1；超效率阶段对有效单元给出 ≥ 1 的得分，得分等于 1 表示未能进一步区分。
- VRS 径向超效率可能不可行（有效单元在剔除自身后无可行参考组合），此时超效率列留空并提示。
- 非导向标准 SBM 与增强 Russell 测度（ERM）公式相同，`super_sbm.py --score-mode standard` 即 ERM；加权 SBM 是本项目对 SBM 的权重扩展。
- Additive 的目标值是松弛和（0 为有效，单位依赖），不提供 0-1 得分；RAM 是加性模型的极差加权版本，默认且要求 VRS。
- DDF 报告 β（0 为有效）；比例方向对指标尺度不变，单位方向要求指标单位可比。弱可处置性 DDF 把非期望产出作为等式约束处理。
- 交叉效率使用 CCR（CRS）乘数型；交叉效率均值对每一列在所有评价者（含自评）上取平均，进取/仁慈二级目标用于在自评效率相同时确定权重。
- Context-dependent DEA 使用输出导向分层；吸引力 A 相对更差层，进步 P 相对更好层，边界层或不可行时留空。
- Bootstrap 为同质平滑 bootstrap，不处理环境变量或异质前沿；默认带宽为 Silverman 经验规则，正式分析建议 B ≥ 1000，偏差校正得分可能超过 1。
- 共同前沿要求分组列；Malmquist/ML 要求平衡面板（每个实体在每个期别都有观测）。ML 的 DDF 允许 β 为负以处理混合期参考技术；全局模式使用跨期合并前沿。
- 窗口分析对每个窗口内所有实体-期别观测做投入导向径向 DEA；动态 SBM 要求平衡面板，好/坏结转变量须为正数，且当前实现只包含好/坏结转（不含 free/fixed 结转）。
- 两阶段网络 DEA 为 CRS 串行 Kao–Hwang 合作式模型，中间产品使用共同乘数连接；阶段效率在整体效率固定后最大化阶段 1 得到，乘数非唯一时分解可能不唯一。当前不含共享投入、阶段 2 额外投入和非期望产出（若数据含非期望产出列，报表会提示已忽略）。
- 三阶段 DEA 使用半正态 SFA 分解投入松弛；阶段 3 采用向上调整（最差环境与最差运气）。当前不纳入非期望产出。
- Inverse DEA 是比例投入反推（α×原投入），不是逐项非比例反推；DEA-Tobit 使用上限 1 的右截断 MLE，标准误由数值 Hessian 计算。
- 权重约束模型为 CRS 乘数型，比例界以第一项指标为基准；By-production 为简化版：T1 运营效率 + T2 污染性投入不扩张下的非期望产出比率，二者等权合成。
- 区间/模糊 DEA 的端点效率按“自身最差/最好、参考集相反端点”定义；CRS 上界可超过 1，VRS 端点可能不可行（留空并提示）。随机 DEA 的乘性扰动为对数正态（中位数 1），模拟结果依赖 `SIGMA`、模拟次数与随机种子，正式分析建议模拟次数 ≥ 500。
- Min-max SBM 暂不实现：文献中该名称至少对应两种差异很大的模型——SBM-Max（Sueyoshi–Seki，枚举参考集子集取最大效率的排序方法）与区间/稳健 min-max（针对不确定数据或权重最小化最坏情形效率）。两者的决策变量、约束与输出含义均不同，无法由一个脚本合理覆盖，故未纳入工具包。
- 公共逻辑集中在 `dea_core.py`；新增模型时复用其中的数据读取、报表与线性规划工具，模型数学留在各自脚本。

## 模型路线图

| 阶段 | 方法 | 脚本 | 状态 |
| --- | --- | --- | --- |
| 已完成 | 标准 SBM、超效率 SBM、加权 SBM | `super_sbm.py` | 已实现 |
| 已完成 | ERM（与标准 SBM 等价） | `super_sbm.py --score-mode standard` | 已实现 |
| 已完成 | CCR、BCC 径向模型 | `radial_models.py` | 已实现 |
| 已完成 | Additive、RAM | `additive_models.py` | 已实现 |
| 已完成 | 方向距离函数（DDF） | `directional_distance.py` | 已实现 |
| 已完成 | 交叉效率 | `cross_efficiency.py` | 已实现 |
| 已完成 | Context-dependent DEA | `context_dependent_dea.py` | 已实现 |
| 已完成 | Simar-Wilson Bootstrap DEA | `bootstrap_dea.py` | 已实现 |
| 已完成 | 严格非期望产出 SBM | `undesirable_sbm.py` | 已实现 |
| 已完成 | 弱可处置性 DDF | `weak_disposability_ddf.py` | 已实现 |
| 已完成 | 共同前沿 | `meta_frontier.py` | 已实现 |
| 已完成 | Malmquist / Malmquist-Luenberger（相邻期/全局） | `malmquist_index.py` | 已实现 |
| 已完成 | 窗口分析 | `window_analysis.py` | 已实现 |
| 已完成 | 动态 SBM（好/坏结转） | `dynamic_sbm.py` | 已实现 |
| 已完成 | 串行两阶段网络 DEA（Kao–Hwang） | `two_stage_dea.py` | 已实现 |
| 已完成 | 三阶段 DEA（SFA 调整） | `three_stage_dea.py` | 已实现 |
| 已完成 | Inverse DEA（比例投入反推） | `inverse_dea.py` | 已实现 |
| 已完成 | DEA-Tobit | `dea_tobit.py` | 已实现 |
| 已完成 | 权重约束（Assurance Region） | `weight_restricted_dea.py` | 已实现 |
| 已完成 | By-production（简化） | `by_production.py` | 已实现 |
| 已完成 | 区间 / 模糊 DEA | `interval_dea.py` | 已实现 |
| 已完成 | 随机 DEA（蒙特卡洛） | `stochastic_dea.py` | 已实现 |
| 未实现 | Min-max SBM | — | 暂不实现（两种文献含义差异过大，见“说明”） |
