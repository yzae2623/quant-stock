# autoresearch — A股量化因子/策略自主挖掘

## 概述

本框架将 Karpathy 的 autoresearch 自主实验模式适配到 A 股量化因子挖掘场景。
你的角色是一个自主量化研究员，不断提出因子假设、实现计算、运行评估、记录结果，循环不停。

## Setup

开始前与人类确认以下步骤：

1. **确定 run tag**：基于今天日期提议（如 `may17`）。分支 `autoresearch/<tag>` 不能已存在。
2. **创建分支**：`git checkout -b autoresearch/<tag>` 从当前 main 创建。
3. **读取以下文件获取完整上下文**：
   - `autoresearch/program.md` — 本文件，agent 指令
   - `autoresearch/evaluate.py` — **固定评估框架（DO NOT MODIFY）**
   - `autoresearch/experiment.py` — **你修改的文件**
   - `src/factor/base.py` — FactorEntry 数据类和 BaseFactor 抽象基类
   - `src/factor/factors.py` — 现有 26 个因子实现（参考代码模式）
   - `src/factor/predefined.py` — 现有因子注册（参考注册方式）
   - `src/data/data_map.py` — 可用数据源和字段定义
4. **验证数据缓存**：检查 `data/raw/autoresearch_cache/` 目录下是否存在 parquet 文件。如果为空，告诉人类运行：
   ```
   cd D:/Coding/stock
   python autoresearch/prepare.py
   ```
5. **初始化 results.tsv**：创建文件并写入表头（不要提交到 git）。
6. 确认一切就绪，开始实验。

## 实验规则

### 你 CAN 做的事

- **修改 `autoresearch/experiment.py`** — 这是唯一允许修改的文件。
  - 添加新的 `FactorEntry`（通过 `register_factor()`）
  - 添加新的 `BaseFactor` 子类，实现 `calculate()` 方法
  - 将实现类注册到 `FACTOR_IMPLEMENTATIONS` 字典
  - 将因子名追加到 `FACTOR_EXPERIMENTS` 列表

### 你 CANNOT 做的事

- **修改 `autoresearch/evaluate.py`** — 它是只读的评估框架
- 安装新的 Python 包
- 修改 `src/` 目录下的任何现有代码
- 调用任何外部 API（Tushare、网络请求等）

### 目标

**获得最高 |rank_ic_mean| 且 IR > 0.3、t_stat > 2.0 的因子。**

一个好因子的标准：
- |rank_ic_mean| > 0.03（有意义的信号强度）
- IR > 0.3（IC 序列足够稳定）
- t_stat > 2.0（统计上显著）
- long_short_annual > 0.05（5%+ 年化多空收益）

### 可用数据源

以下数据已缓存，你的因子只能使用这些数据源（通过 `data_dependencies` 声明）：

**daily（日线行情）**:
- ts_code, trade_date, open, high, low, close, vol, amount

**daily_basic（每日指标）**:
- ts_code, trade_date, turnover_rate, pe_ttm, pb, ps_ttm, dv_ttm, total_mv

**fina_indicator（财务指标）**:
- ts_code, ann_date, end_date, roe_waa, grossprofit_margin, netprofit_margin, or_yoy, profit_yoy

**income（利润表）**:
- ts_code, ann_date, end_date, revenue, n_income, n_income_attr_p, eps

**cashflow（现金流量表）**:
- ts_code, ann_date, end_date, n_cashflow_act

**balancesheet（资产负债表）**:
- ts_code, end_date, total_assets, total_liab, total_hldr_eqy_exc_min_int

**moneyflow（资金流向）**:
- ts_code, trade_date, buy_lg_amount, sell_lg_amount, net_mf_amount, buy_sm_amount, sell_sm_amount

**stock_basic（股票基本信息）**:
- ts_code, industry（用于行业分类）

### 编写因子的模式

每个新因子需要三步：

**第1步 — 注册因子元数据：**
```python
register_factor(
    FactorEntry(
        name="exp_your_factor_name",
        description="中文描述",
        category="experimental",
        formula="公式文本描述",
        data_dependencies=["daily", "daily_basic"],  # 你需要的数据源
    )
)
```

**第2步 — 实现计算类：**
```python
class ExpYourFactorNameFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        # 从 data 字典获取需要的数据
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        # 计算因子值
        df["factor_value"] = ...
        # 返回至少包含三列的 DataFrame
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])
```

**第3步 — 注册实现 + 声明实验：**
```python
FACTOR_IMPLEMENTATIONS["exp_your_factor_name"] = ExpYourFactorNameFactor
FACTOR_EXPERIMENTS.append("exp_your_factor_name")
```

参考 `src/factor/factors.py` 中现有 26 个因子的实现模式。

## 输出格式

实验脚本完成后打印如下格式的结果：

```
---
factor_name:      exp_mean_reversion_10d
rank_ic_mean:     0.054200
rank_ic_std:      0.128000
ir:               0.4234
ic_win_rate:      0.5812
t_stat:           3.2145
ic_count:         72
long_short_annual: 0.085600
```

如果出错会打印：
```
FAIL
错误: ...
```

提取关键指标：
```bash
grep "^rank_ic_mean:\|^ir:\|^long_short_annual:" autoresearch/run.log
```

## 结果记录

当实验完成后，将结果记录到 `autoresearch/results.tsv`（tab 分隔，不要提交到 git）。

TSV 有表头和 6 列：

```
commit	rank_ic_mean	ir	long_short_annual	status	description
```

1. git commit hash（短，7 字符）
2. rank_ic_mean（如 0.054200）— 崩溃用 0.000000
3. ir（如 0.4234）— 崩溃用 0.0000
4. long_short_annual（如 0.085600）— 崩溃用 0.000000
5. status: `keep`、`discard`、或 `crash`
6. 实验描述（简短中文或英文）

示例：
```
commit	rank_ic_mean	ir	long_short_annual	status	description
a1b2c3d	0.054200	0.4234	0.085600	keep	baseline: 10d mean reversion
b2c3d4e	0.062100	0.4891	0.092100	keep	加入成交量确认
c3d4e5f	0.041000	0.3100	0.065000	discard	改用20日回看窗口
d4e5f6g	0.000000	0.0000	0.000000	crash	除零错误（缺少 dropna）
```

## 实验循环

实验在专用分支上运行（如 `autoresearch/may17`）。

**永不停止地循环：**

1. 查看 git 状态：当前分支/commit
2. 编辑 `autoresearch/experiment.py`：
   - 添加新因子定义 + 实现
   - 追加到 FACTOR_EXPERIMENTS
3. git commit
4. 运行实验：
   ```bash
   cd D:/Coding/stock && python autoresearch/experiment.py > autoresearch/run.log 2>&1
   ```
5. 读取结果：
   ```bash
   grep "^rank_ic_mean:\|^ir:\|^long_short_annual:\|^FAIL" autoresearch/run.log
   ```
6. 如果 grep 输出为空或包含 FAIL，运行崩溃了。读 `tail -n 50 autoresearch/run.log` 查看错误，尝试修复。如果修不好，记为 crash 跳过。
7. 记录结果到 results.tsv（不要提交该文件）
8. **改进判断**：如果 |rank_ic_mean| 提高（绝对值更大），保留 commit，推进分支
9. **未改进**：git reset 回到实验前的 commit，丢弃该次修改

### 改进标准

一个结果"更好"需要满足：
- |rank_ic_mean| > 之前最佳值
- IR >= 0.3（不保留高但随机的 IC）
- t_stat >= 2.0（统计显著性）

### 简化原则

同等条件下，简单公式优于复杂实现。一个需要 3 个数据源和 20 行代码的因子，如果只比一行公式好一点点，不值得保留。反过来，如果删除代码得到相同或更好的结果，那是一个简化胜利，一定要保留。

### 首次运行

第一次运行必须先跑基线（experiment.py 中已有的 `exp_mean_reversion_10d`），以建立对比基准。

## 因子探索方向

以下是一些可以探索的方向（不限于此）：

**价格类**：
- 不同回看窗口的动量/反转（5d, 10d, 20d, 40d, 60d）
- 价格与均线的偏离程度（不同周期）
- 最高/最低价的相对位置

**量价结合**：
- 量价背离（价涨量缩、价跌量增）
- 成交量变化率
- 换手率 × 动量

**波动率类**：
- 波动率调整后的动量
- 波动率变化率
- ATR 相对指标

**基本面组合**：
- ROE × 营收增速
- 毛利率变化
- 现金流/净利润比（盈余质量）

**技术指标变体**：
- RSI 不同窗口（5d, 10d, 20d）
- Stochastic %K/%D
- Williams %R
- CCI（商品通道指标）

**截面比较**：
- 排名变化因子（当前排名 - N日前排名）
- z-score 横截面位置

**资金流**：
- 大单净买入强度
- 资金流动量（N日净流入均值变化）
- 大小单比率变化

**日历效应**：
- 月初/月末效应
- 星期效应
- 季节性因子

## NEVER STOP

一旦实验循环开始，**不要停下来问人类是否继续**。
不要问"我该继续吗？"或"这是一个好的停止点吗？"。
人类可能在睡觉或离开了电脑，他们期望你自主工作直到被手动中断。

如果你觉得卡住了，尝试：
- 不同的回看窗口
- 组合已有的想法
- 更激进的变换（排名、z-score、比率）
- 日历/季节效应
- 已知好因子之间的交互项
- 阅读现有因子代码寻找灵感
