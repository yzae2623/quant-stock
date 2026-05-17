"""autoresearch 实验文件 — Agent 修改此文件来定义新因子/策略。

使用方法:
    1. 在下方添加新的 FactorEntry + BaseFactor 子类
    2. 注册到 FACTOR_IMPLEMENTATIONS
    3. 将因子名追加到 FACTOR_EXPERIMENTS
    4. 运行: python autoresearch/experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from pandas import DataFrame

from src.factor.base import BaseFactor, FactorEntry
from src.factor.factors import FACTOR_IMPLEMENTATIONS
from src.factor.registry import register_factor

# ═══════════════════════════════════════════════════════════════
#  因子定义区 — Agent 在此添加新因子
# ═══════════════════════════════════════════════════════════════

# --- Baseline: 10日均值回归因子 ---
register_factor(
    FactorEntry(
        name="exp_mean_reversion_10d",
        description="10日均值回归因子：偏离SMA越大，反转预期越强",
        category="experimental",
        formula="-(close - SMA(close,10)) / SMA(close,10)",
        data_dependencies=["daily"],
    )
)


class ExpMeanReversion10dFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        sma10 = df.groupby("ts_code")["close"].transform(
            lambda x: x.rolling(10, min_periods=10).mean()
        )
        df["factor_value"] = -(df["close"] - sma10) / sma10.replace(0, np.nan)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_mean_reversion_10d"] = ExpMeanReversion10dFactor

# --- Exp #3: 20日EMA偏离因子 ---
register_factor(
    FactorEntry(
        name="exp_ema_deviation_20d",
        description="20日EMA偏离因子：价格偏离EMA20越大，反转预期越强",
        category="experimental",
        formula="-(close - EMA(close,20)) / EMA(close,20)",
        data_dependencies=["daily"],
    )
)


class ExpEmaDeviation20dFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["factor_value"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_ema_deviation_20d"] = ExpEmaDeviation20dFactor

# --- Agent: 在上方添加新因子 ---


# ═══════════════════════════════════════════════════════════════
#  实验配置
# ═══════════════════════════════════════════════════════════════

EXPERIMENT_MODE = "factor"  # "factor" 或 "strategy"
FACTOR_EXPERIMENTS = ["exp_mean_reversion_10d", "exp_ema_deviation_20d"]
STRATEGY_EXPERIMENTS: list[str] = []


# ═══════════════════════════════════════════════════════════════
#  运行
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from evaluate import run_experiment

    if EXPERIMENT_MODE == "factor":
        target = FACTOR_EXPERIMENTS[-1]
    else:
        target = STRATEGY_EXPERIMENTS[-1]

    run_experiment(mode=EXPERIMENT_MODE, target=target)
