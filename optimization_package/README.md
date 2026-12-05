# 技术分析指标优化工具 - 部署包

## 概述

本工具通过遗传算法(GA)对A股30年历史数据进行多轮次优化，为不同市场体制(牛市/熊市/震荡/暴跌/反弹)分别找到最优技术分析参数，产出多套指标体系。

**优化目标**: 6-18个月持有期，正收益率，>80%概率超10%收益。

## 目录结构

```
仓库根 (StockQuant/)
├── pack.py                 # 打包脚本 (在本目录运行: python pack.py)
├── skills/                 # 主链真相源 (唯一真相源, 请勿手改)
│   ├── market_regime_classifier.py   # 大盘态势分类
│   ├── historical_data_manager.py    # Parquet数据管理
│   ├── parameter_space.py            # 26维参数空间
│   ├── vectorized_backtest.py        # 向量化回测引擎
│   ├── optimization_engine.py        # GA优化引擎
│   ├── optimized_params.py           # 优化结果 -> 生产参数下发契约
│   ├── interop_export.py             # 导出为 A 仓可消费形态 (含逐维证据标注)
│   └── ...                           # 其他依赖模块
│
optimization_package/       # 部署包 (可整体复制到目标电脑)
├── README.md               # 本文档
├── requirements.txt        # Python依赖
├── fetch_data.py           # 阶段1: 数据获取(需联网)
├── run_optimize.py         # 阶段2: 参数优化(离线)
├── run_fetch.bat / run_optimize.bat   # Windows 一键脚本
├── skills/                 # 核心模块 (由 pack.py 按依赖闭包自动生成)
└── stock_data/             # 数据目录 (运行后生成)
    ├── historical/         # Parquet历史数据
    ├── regime_labels.csv   # 大盘体制标签
    ├── optimization_result.json  # 优化结果
    └── reports/            # 优化报告
```

> `pack.py` 按 **import 依赖闭包**自动发现要打包的模块 (AST 扫描 + 递归),
> 主链新增依赖不会漏打; 产物带 `PROVENANCE.json` (源 commit + 每文件 sha256),
> 可自证来自哪个版本。

## 与 A 仓的分工 (B 算参数, A 做日常分析)

本仓定位为**参数优化器**; A 仓 (skills-quant-framework) 定位为**日常分析引擎**。
两者的参数契约通过 `optimized_params.py` / `interop_export.py` 打通:

```bash
# 1) 本仓优化并落盘
python optimization_package/run_optimize.py

# 2) 导出为 A 仓可直接消费的形态 (死维回退 + 逐维证据标注)
python -c "import sys; sys.path.insert(0, 'skills');   from interop_export import export_for_a;   export_for_a('stock_data/optimization_result.json',                out_path='stock_data/optimization_result.for_a.json')"

# 3) A 仓加载 (A 侧的 optimized_params.load_optimized_params 直接可读)
```

导出物里的 `interop.param_evidence` 逐维标注: `optimized` = 该维在本仓回测
主路径被消费、fitness 有依据; `inert` = 本仓 GA 中**无 fitness 依据的死维**,
导出时已回退到参数空间规范默认值; `mode_switch` = 模式开关。

`use_weighted_scoring` 一律为 `False` —— 如实反映本仓回测主路径是投票制
(恒无 4 因子加权评分分支)。这样 A 侧不会去消费那 6 个无依据的评分维。

导出物还会带 `interop.caveats`(已知边界) 与落盘的 `execution_model`(成交口径):

| 产出路径 | 指标新鲜度 | 入场成交 | 与 A 仓的关系 |
|----------|-----------|---------|--------------|
| CPU (`vectorized_backtest.py`) | 决策时均线比 A 晚一根 bar | 次日开盘 | 成交口径与 A 一致, 指标新鲜度差一根 bar |
| GPU (`gpu_backtest.py`) | 与 A 同新鲜度 | **信号当根收盘价** | 指标口径与 A 一致, 但成交偏乐观 |

⚠️ A 仓固定次日开盘成交。**若本批参数由 GPU 路径产出, 其回测收益相对 A 侧实盘
是高估**, 迁到 A 后须以 A 侧回测重新校准。落盘 JSON 的 `execution_model.path`
会记录实际走的哪条路径。

## 快速开始

### 1. 环境准备

```bash
# 安装Python依赖
pip install -r requirements.txt

# 验证安装
python -c "import pandas, numpy, akshare, pyarrow; print('OK')"
```

### 2. 打包(在仓库根目录运行)

```bash
cd StockQuant
python pack.py
```

这会把主链 `skills/` 按 import 依赖闭包复制到 `optimization_package/skills/`,
并写入 `PROVENANCE.json`。之后将整个 `optimization_package/` 目录复制到目标电脑
即可 —— 包内已含入口脚本与依赖清单, **在目标电脑上从任意目录运行都指向包内的
`stock_data/`** (路径基准统一为 `__file__`, 与 CWD 无关)。

### 3. 数据获取(需联网, 约2-4小时)

```bash
# 获取500只股票 + 大盘指数 + 体制标签
python fetch_data.py

# 或获取更多
python fetch_data.py --n 1000

# 或全量A股(~5000只, 约8-12小时)
python fetch_data.py --full
```

### 4. 参数优化(离线, 约4-8小时)

```bash
# 标准优化(推荐)
python run_optimize.py

# 快速测试(约30分钟)
python run_optimize.py --preset quick

# 深度优化(约8-12小时)
python run_optimize.py --preset thorough

# 自定义参数
python run_optimize.py --n-stocks 80 --pop 100 --gen 50 --mode full
```

### 5. 查看结果

```bash
# 优化结果
cat stock_data/optimization_result.json

# 文本报告
cat stock_data/reports/indicator_systems.txt

# HTML报告(浏览器打开)
start stock_data/reports/indicator_systems.html
```

### 6. 复制结果回原项目

```bash
# 将以下文件复制回原项目的 stock_data/ 目录
cp stock_data/optimization_result.json /原项目路径/stock_data/
cp stock_data/reports/* /原项目路径/stock_data/reports/
```

## 详细说明

### 优化模式

| 模式 | 说明 | 耗时 |
|------|------|------|
| `global` | 全局优化，找通用基线参数 | ~1h |
| `regime` | 按体制分别优化，找体制专属参数 | ~2h |
| `robust` | 稳健优化，找跨体制都不差的参数 | ~1h |
| `iterative` | 多轮迭代精炼 | ~2h |
| `full` | 完整流程: 全局→体制→稳健→迭代 | ~6h |

### 预设配置

| 预设 | 种群 | 代数 | 样本 | 耗时 | 适用场景 |
|------|------|------|------|------|----------|
| `quick` | 30 | 10 | 20 | ~30min | 验证流程 |
| `standard` | 100 | 50 | 50 | ~4h | 日常优化 |
| `production` | 100 | 50 | 80 | ~6h | 生产环境 |
| `thorough` | 150 | 80 | 100 | ~10h | 最终优化 |

### 参数空间(26维)

**指标参数 (13个)**:
- MA: fast(3-30), mid(10-60), slow(15-120)
- MACD: fast(6-20), slow(18-40), signal(5-15)
- RSI: period(5-30), oversold(15-40), overbought(60-85)
- KDJ: n(5-21)
- BB: period(10-40), std(1.0-3.5)
- ATR: period(7-28)

**评分权重 (4个)**: 趋势/动量/风险/近期表现

**信号阈值 (4个)**: 买入/卖出信号强度, 综合评分阈值

**仓位参数 (5个)**: 止损(3-15%)/止盈(10-50%)/仓位(30-100%)/追踪止损(3-15%)/最短持有(10-90天)

> 注: 评分权重 4 个 + 综合评分阈值 2 个虽在参数空间内, 但本仓 GA 的适应度
> 路径(投票制回测)**不消费它们** -> 无 fitness 依据, 导出给 A 仓时会回退到
> 规范默认值, 详见下方「与 A 仓的分工」。

### 适应度函数

```
fitness = 0.40 * 达标率(>10%收益)
        + 0.25 * 中位收益率
        + 0.20 * 中位夏普比率
        + 0.15 * 回撤惩罚(越小越好)
```

### 窗口化评估 (Walk-Forward 切窗)

- warmup 前置: 120 个交易日 (跳过前 train_window 天)
- 评估窗口: 252 个交易日 (约1年)
- 步进: 63 个交易日 (约3个月)

> ⚠️ 这些窗口是**适应度的评估集, 不是样本外验证集**。本仓 train/val/test
> 切分链未接线(`splits_dir` 无调用方, `_get_split_data` 未加载时返回全集),
> GA 的适应度 = 全部窗口上的聚合表现 -> 产出参数属**样本内选择**, 未经样本外
> 验证。落盘 JSON 的 `oos_policy.isolation` 会如实记为 `none`。

## 预期输出

优化完成后产出类似以下的多套指标体系:

```
==============================================================================
  指标体系 #1: "牛市追涨型"
  适用场景: 大盘处于上升趋势，MA60>MA120，市场情绪乐观
==============================================================================
  历史表现:
    中位收益率: +18.3%
    超10%收益概率: 87%
    中位夏普比: 1.42
    中位最大回撤: -12.1%

  指标参数:
    MA: fast=8, slow=30
    MACD: fast=10, slow=24, signal=7
    RSI: period=10, oversold=35, overbought=75
    评分权重: 趋势40% + 动量30% + 风险10% + 近期表现20%
    买入阈值: score>=55  止损/止盈: 8%/25%

==============================================================================
  指标体系 #2: "熊市防御型"
  适用场景: 大盘处于下降趋势，MA60<MA120，市场恐慌
==============================================================================
  ...

==============================================================================
  指标体系 #3: "震荡市高抛低吸型"
  适用场景: 大盘横盘整理，无明确方向
==============================================================================
  ...

==============================================================================
  指标体系 #4: "通用稳健型"
  适用场景: 不确定市场方向时的默认策略
==============================================================================
  ...
```

## 故障排除

**Q: akshare获取数据失败**
- 检查网络连接
- 尝试增加 `--delay 0.5`
- 部分股票可能已退市，属正常跳过

**Q: 优化太慢**
- 使用 `--preset quick` 先验证流程
- 减少 `--n-stocks` 或 `--pop` / `--gen`
- 每代约5分钟(15个体), 50代约4小时

**Q: 内存不足**
- 减少 `--n-stocks` (每只股票约占1MB内存)
- 使用64位Python

**Q: 优化结果不理想**
- 增加样本量 `--n-stocks 100`
- 增加代数 `--gen 80`
- 检查体制标签是否合理

## 文件说明

| 文件 | 用途 |
|------|------|
| `optimization_result.json` | 优化产出的多套指标体系(核心产物) |
| `regime_labels.csv` | 大盘每日体制标签 |
| `regime_report.txt` | 体制分类统计报告 |
| `reports/indicator_systems.*` | 可读的优化报告(text/md/html) |
| `historical/*.parquet` | 股票历史数据缓存 |
