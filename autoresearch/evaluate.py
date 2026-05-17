"""autoresearch 固定评估框架 — DO NOT MODIFY。

因子和策略的评估入口，从本地缓存读取数据，运行完整的评估管线，
输出标准化结果供 grep 提取。

用法（由 experiment.py 调用，不直接运行）:
    from evaluate import run_experiment
    run_experiment(mode="factor", target="exp_mean_reversion_10d")
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

from src.factor.backtest import (
    calc_factor_ic,
    calc_factor_report,
    prepare_factor_data,
    quantile_backtest,
)
from src.factor.factors import FACTOR_IMPLEMENTATIONS
from src.factor.processor import FactorProcessor
from src.factor.registry import get_factor

# ---------------------------------------------------------------------------
# 固定常量（DO NOT MODIFY）
# ---------------------------------------------------------------------------

CACHE_DIR = Path(project_root) / "data" / "raw" / "autoresearch_cache"
FORWARD_DAYS = 20
N_QUANTILES = 5
PROCESSOR_STEPS = ["winsorize", "standardize"]
MAD_THRESHOLD = 3.0
MIN_IC_PERIODS = 20  # IC 计算最少期数
MIN_CROSS_SECTION = 30  # 每期最少股票数

# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

_cached_data: dict[str, pd.DataFrame] | None = None


def load_cached_data() -> dict[str, pd.DataFrame]:
    """从缓存加载所有可用数据。返回 {api_name: DataFrame}。"""
    global _cached_data
    if _cached_data is not None:
        return _cached_data

    data: dict[str, pd.DataFrame] = {}
    parquet_files = [
        "daily", "daily_basic", "fina_indicator", "income",
        "cashflow", "balancesheet", "moneyflow", "stock_basic", "index_daily",
    ]
    for name in parquet_files:
        path = CACHE_DIR / f"{name}.parquet"
        if path.exists():
            data[name] = pd.read_parquet(path)

    # 必须数据
    if "daily" not in data:
        raise FileNotFoundError(f"缺少必要数据: daily.parquet，请先运行 prepare.py")

    _cached_data = data
    return data


def load_constituents() -> list[str]:
    """返回成分股列表。"""
    path = CACHE_DIR / "constituents.parquet"
    if not path.exists():
        raise FileNotFoundError("缺少 constituents.parquet，请先运行 prepare.py")
    df = pd.read_parquet(path)
    return df["ts_code"].tolist()


# ---------------------------------------------------------------------------
# 因子评估
# ---------------------------------------------------------------------------

@dataclass
class FactorEvalResult:
    factor_name: str
    rank_ic_mean: float
    rank_ic_std: float
    ir: float
    ic_win_rate: float
    t_stat: float
    ic_count: int
    long_short_annual: float


def evaluate_factor(factor_name: str) -> FactorEvalResult:
    """评估单个注册因子。

    1. 从注册表获取 FactorEntry 和 BaseFactor 类
    2. 加载所需数据
    3. 计算因子值
    4. 应用 FactorProcessor（winsorize + z-score）
    5. 过滤只保留成分股
    6. 运行 IC 分析 + 分层回测
    7. 返回 FactorEvalResult
    """
    # 获取因子注册信息
    try:
        entry = get_factor(factor_name)
    except KeyError:
        raise ValueError(f"因子未注册: {factor_name}。请先在 experiment.py 中用 register_factor() 注册。")

    # 获取因子计算类
    if factor_name not in FACTOR_IMPLEMENTATIONS:
        raise ValueError(
            f"因子未实现: {factor_name}。请先在 experiment.py 中将实现类加入 FACTOR_IMPLEMENTATIONS。"
        )
    factor_cls = FACTOR_IMPLEMENTATIONS[factor_name]

    # 加载数据
    all_data = load_cached_data()
    constituents = load_constituents()
    daily_df = all_data["daily"]

    # 准备因子所需数据
    deps = entry.data_dependencies
    factor_data: dict[str, pd.DataFrame] = {}
    for dep in deps:
        if dep not in all_data:
            raise FileNotFoundError(
                f"因子 {factor_name} 需要数据源 {dep}，但缓存中不存在。"
                f"可用数据源: {list(all_data.keys())}"
            )
        factor_data[dep] = all_data[dep]

    # 计算因子值
    calculator = factor_cls(entry)
    factor_df = calculator.calculate(factor_data)

    if factor_df is None or factor_df.empty:
        raise ValueError(f"因子计算结果为空: {factor_name}")

    # 过滤只保留成分股
    factor_df = factor_df[factor_df["ts_code"].isin(constituents)]

    # 预处理
    processor = FactorProcessor(steps=PROCESSOR_STEPS, mad_threshold=MAD_THRESHOLD)
    factor_df = processor.process(factor_df)

    if factor_df.empty:
        raise ValueError(f"预处理后因子为空: {factor_name}")

    # 合并下期收益
    merged = prepare_factor_data(factor_df, daily_df, forward_days=FORWARD_DAYS)
    if merged.empty or len(merged) < 500:
        raise ValueError(f"回测数据不足: {factor_name} ({len(merged)} 行)")

    # IC 分析
    ic_df = calc_factor_ic(merged)
    if ic_df.empty or len(ic_df) < MIN_IC_PERIODS:
        raise ValueError(f"IC 期数不足: {factor_name} ({len(ic_df)} 期)")

    report = calc_factor_report(ic_df, factor_name=factor_name)

    # 分层回测
    _, quantile_stats = quantile_backtest(merged, n_quantiles=N_QUANTILES)
    long_short = quantile_stats.get("long_short_annual", 0.0)

    return FactorEvalResult(
        factor_name=factor_name,
        rank_ic_mean=report.ic_mean,
        rank_ic_std=report.ic_std,
        ir=report.ir,
        ic_win_rate=report.ic_win_rate,
        t_stat=report.t_stat,
        ic_count=report.ic_count,
        long_short_annual=long_short,
    )


def print_factor_result(result: FactorEvalResult) -> None:
    """打印标准化结果块（类似 autoresearch 的 --- 格式）。"""
    print("---")
    print(f"factor_name:      {result.factor_name}")
    print(f"rank_ic_mean:     {result.rank_ic_mean:.6f}")
    print(f"rank_ic_std:      {result.rank_ic_std:.6f}")
    print(f"ir:               {result.ir:.4f}")
    print(f"ic_win_rate:      {result.ic_win_rate:.4f}")
    print(f"t_stat:           {result.t_stat:.4f}")
    print(f"ic_count:         {result.ic_count}")
    print(f"long_short_annual: {result.long_short_annual:.6f}")


# ---------------------------------------------------------------------------
# 策略评估（预留）
# ---------------------------------------------------------------------------

@dataclass
class StrategyEvalResult:
    strategy_name: str
    total_return: float
    annual_return: float
    sharpe_ratio: float
    max_drawdown: float
    num_trades: int


def evaluate_strategy(strategy_name: str) -> StrategyEvalResult:
    """评估单个注册策略（预留接口）。"""
    raise NotImplementedError("策略评估暂未实现，当前版本仅支持因子评估 (mode='factor')")


def print_strategy_result(result: StrategyEvalResult) -> None:
    print("---")
    print(f"strategy_name:    {result.strategy_name}")
    print(f"total_return:     {result.total_return:.6f}")
    print(f"annual_return:    {result.annual_return:.6f}")
    print(f"sharpe_ratio:     {result.sharpe_ratio:.4f}")
    print(f"max_drawdown:     {result.max_drawdown:.6f}")
    print(f"num_trades:       {result.num_trades}")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_experiment(mode: str = "factor", target: str = "") -> None:
    """运行单个实验并打印结果。

    Args:
        mode: "factor" 或 "strategy"
        target: 因子/策略名称
    """
    if not target:
        print("FAIL")
        print("错误: 未指定评估目标")
        return

    try:
        if mode == "factor":
            result = evaluate_factor(target)
            print_factor_result(result)
        elif mode == "strategy":
            result = evaluate_strategy(target)
            print_strategy_result(result)
        else:
            print("FAIL")
            print(f"错误: 未知模式 {mode}")
    except Exception as e:
        print("FAIL")
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
