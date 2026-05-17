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

# --- Exp #4: 量价背离因子 ---
register_factor(
    FactorEntry(
        name="exp_volume_price_diverge",
        description="量价背离因子：10日收益率与成交量变化的负相关",
        category="experimental",
        formula="-corr(pct_change(close,10), pct_change(vol,10))",
        data_dependencies=["daily"],
    )
)


class ExpVolumePriceDivergeFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "vol"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["vol_chg_10"] = df.groupby("ts_code")["vol"].pct_change(10)
        df["factor_value"] = df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["vol_chg_10"])
        ).reset_index(level=0, drop=True)
        df["factor_value"] = -df["factor_value"]
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_volume_price_diverge"] = ExpVolumePriceDivergeFactor

# --- Exp #12: 量价背离（成交额版）---
register_factor(
    FactorEntry(
        name="exp_amount_price_diverge",
        description="量价背离因子（成交额版）：10日收益与成交额变化的负相关",
        category="experimental",
        formula="-corr(pct_change(close,10), pct_change(amount,10))",
        data_dependencies=["daily"],
    )
)


class ExpAmountPriceDivergeFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg_10"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["factor_value"] = df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg_10"])
        ).reset_index(level=0, drop=True)
        df["factor_value"] = -df["factor_value"]
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_amount_price_diverge"] = ExpAmountPriceDivergeFactor

# --- Exp #19: 60日收益偏度因子 ---
register_factor(
    FactorEntry(
        name="exp_skewness_60d",
        description="60日收益偏度因子：更长窗口的偏度，捕捉结构性收益分布",
        category="experimental",
        formula="-skew(daily_return, 60)",
        data_dependencies=["daily"],
    )
)


class ExpSkewness60dFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["factor_value"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(60, min_periods=40).skew()
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_skewness_60d"] = ExpSkewness60dFactor

# --- Exp #20: 40日收益偏度因子 ---
register_factor(
    FactorEntry(
        name="exp_skewness_40d",
        description="40日收益偏度因子：20日和60日之间的窗口优化",
        category="experimental",
        formula="-skew(daily_return, 40)",
        data_dependencies=["daily"],
    )
)


class ExpSkewness40dFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["factor_value"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(40, min_periods=25).skew()
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_skewness_40d"] = ExpSkewness40dFactor

# --- Exp #21: 30日收益偏度因子 ---
register_factor(
    FactorEntry(
        name="exp_skewness_30d",
        description="30日收益偏度因子：继续细化最优窗口",
        category="experimental",
        formula="-skew(daily_return, 30)",
        data_dependencies=["daily"],
    )
)


class ExpSkewness30dFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["factor_value"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_skewness_30d"] = ExpSkewness30dFactor

# --- Exp #23: 成交额加权收益偏度因子 ---
register_factor(
    FactorEntry(
        name="exp_weighted_skewness",
        description="成交额加权收益偏度：用amount权重调整收益率后计算30日偏度",
        category="experimental",
        formula="-skew(amount-weighted(daily_return), 30)",
        data_dependencies=["daily"],
    )
)


class ExpWeightedSkewnessFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["w_ret"] = df["ret"] * df["amount"]
        df["factor_value"] = -df.groupby("ts_code")["w_ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_weighted_skewness"] = ExpWeightedSkewnessFactor

# --- Exp #24: 偏度×量价背离排名组合因子 ---
register_factor(
    FactorEntry(
        name="exp_skew_diverge_combo",
        description="偏度+量价背离排名组合：rank(30日偏度) + rank(量价背离)",
        category="experimental",
        formula="rank(-skew(ret,30)) + rank(-corr(ret,amt_chg))",
        data_dependencies=["daily"],
    )
)


class ExpSkewDivergeComboFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["skew"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        df["skew_rank"] = df.groupby("trade_date")["skew"].rank(pct=True)
        df["div_rank"] = df.groupby("trade_date")["diverge"].rank(pct=True)
        df["factor_value"] = df["skew_rank"] + df["div_rank"]
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_skew_diverge_combo"] = ExpSkewDivergeComboFactor

# --- Exp #25: 偏度×量价背离×EMA偏离三因子组合 ---
register_factor(
    FactorEntry(
        name="exp_triple_combo",
        description="三因子组合：rank(偏度) + rank(量价背离) + rank(EMA偏离)",
        category="experimental",
        formula="rank(-skew) + rank(-corr(ret,amt)) + rank(-EMA偏离)",
        data_dependencies=["daily"],
    )
)


class ExpTripleComboFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        # skewness signal
        df["skew"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        # divergence signal
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        # EMA deviation signal
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        # rank combo
        df["skew_rank"] = df.groupby("trade_date")["skew"].rank(pct=True)
        df["div_rank"] = df.groupby("trade_date")["diverge"].rank(pct=True)
        df["ema_rank"] = df.groupby("trade_date")["ema_dev"].rank(pct=True)
        df["factor_value"] = df["skew_rank"] + df["div_rank"] + df["ema_rank"]
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_triple_combo"] = ExpTripleComboFactor

# --- Exp #26: 四因子排名组合 ---
register_factor(
    FactorEntry(
        name="exp_quad_combo",
        description="四因子组合：rank(偏度) + rank(量价背离) + rank(EMA偏离) + rank(加权偏度)",
        category="experimental",
        formula="rank(-skew) + rank(-corr) + rank(-EMA偏离) + rank(-wskew)",
        data_dependencies=["daily"],
    )
)


class ExpQuadComboFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        # skewness
        df["skew"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        # weighted skewness
        df["w_ret"] = df["ret"] * df["amount"]
        df["wskew"] = -df.groupby("ts_code")["w_ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        # divergence
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        # EMA deviation
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        # rank combo
        df["factor_value"] = (
            df.groupby("trade_date")["skew"].rank(pct=True)
            + df.groupby("trade_date")["wskew"].rank(pct=True)
            + df.groupby("trade_date")["diverge"].rank(pct=True)
            + df.groupby("trade_date")["ema_dev"].rank(pct=True)
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_quad_combo"] = ExpQuadComboFactor

# --- Exp #27: 五因子排名组合 ---
register_factor(
    FactorEntry(
        name="exp_penta_combo",
        description="五因子组合：四因子+60日长周期偏度排名",
        category="experimental",
        formula="rank(-skew30) + rank(-wskew) + rank(-corr) + rank(-EMA偏离) + rank(-skew60)",
        data_dependencies=["daily"],
    )
)


class ExpPentaComboFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        # 30d skewness
        df["skew30"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        # 60d skewness
        df["skew60"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(60, min_periods=40).skew()
        )
        # weighted skewness
        df["w_ret"] = df["ret"] * df["amount"]
        df["wskew"] = -df.groupby("ts_code")["w_ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        # divergence
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        # EMA deviation
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        # rank combo
        df["factor_value"] = (
            df.groupby("trade_date")["skew30"].rank(pct=True)
            + df.groupby("trade_date")["skew60"].rank(pct=True)
            + df.groupby("trade_date")["wskew"].rank(pct=True)
            + df.groupby("trade_date")["diverge"].rank(pct=True)
            + df.groupby("trade_date")["ema_dev"].rank(pct=True)
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_penta_combo"] = ExpPentaComboFactor

# --- Exp #31: 五因子+波动率背离组合 ---
register_factor(
    FactorEntry(
        name="exp_penta_voldiv_combo",
        description="六因子组合：五因子+波动率-成交额背离排名",
        category="experimental",
        formula="五因子 + rank(-corr(vol_chg, amt_chg))",
        data_dependencies=["daily"],
    )
)


class ExpPentaVoldivComboFactor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["skew30"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        df["skew60"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(60, min_periods=40).skew()
        )
        df["w_ret"] = df["ret"] * df["amount"]
        df["wskew"] = -df.groupby("ts_code")["w_ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        # volatility-amount divergence
        df["vol5"] = df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(5, min_periods=5).std()
        )
        df["vol_chg"] = df.groupby("ts_code")["vol5"].pct_change(10)
        df["voldiv"] = -df.groupby("ts_code").apply(
            lambda g: g["vol_chg"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        df["factor_value"] = (
            df.groupby("trade_date")["skew30"].rank(pct=True)
            + df.groupby("trade_date")["skew60"].rank(pct=True)
            + df.groupby("trade_date")["wskew"].rank(pct=True)
            + df.groupby("trade_date")["diverge"].rank(pct=True)
            + df.groupby("trade_date")["ema_dev"].rank(pct=True)
            + df.groupby("trade_date")["voldiv"].rank(pct=True)
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_penta_voldiv_combo"] = ExpPentaVoldivComboFactor

# --- Exp #34: z-score六因子组合v2 ---
register_factor(
    FactorEntry(
        name="exp_zscore_hexa_v2",
        description="z-score六因子组合v2：截面z-score求和",
        category="experimental",
        formula="zscore(-skew30) + zscore(-skew60) + zscore(-wskew) + zscore(-corr) + zscore(-EMA偏离) + zscore(-voldiv)",
        data_dependencies=["daily"],
    )
)


class ExpZscoreHexaV2Factor(BaseFactor):
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["ret"] = df.groupby("ts_code")["close"].pct_change()
        df["skew30"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        df["skew60"] = -df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(60, min_periods=40).skew()
        )
        df["w_ret"] = df["ret"] * df["amount"]
        df["wskew"] = -df.groupby("ts_code")["w_ret"].transform(
            lambda x: x.rolling(30, min_periods=20).skew()
        )
        df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
        df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
        df["diverge"] = -df.groupby("ts_code").apply(
            lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        df["vol5"] = df.groupby("ts_code")["ret"].transform(
            lambda x: x.rolling(5, min_periods=5).std()
        )
        df["vol_chg"] = df.groupby("ts_code")["vol5"].pct_change(10)
        df["voldiv"] = -df.groupby("ts_code").apply(
            lambda g: g["vol_chg"].rolling(20, min_periods=15).corr(g["amt_chg"])
        ).reset_index(level=0, drop=True)
        ema20 = df.groupby("ts_code")["close"].transform(
            lambda x: x.ewm(span=20, adjust=False).mean()
        )
        df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)
        for col in ["skew30", "skew60", "wskew", "diverge", "ema_dev", "voldiv"]:
            g = df.groupby("trade_date")[col]
            mean = g.transform("mean")
            std = g.transform("std")
            std = std.where(std > 0, np.nan)
            df["z_" + col] = (df[col] - mean) / std
        df["factor_value"] = (
            df["z_skew30"] + df["z_skew60"] + df["z_wskew"]
            + df["z_diverge"] + df["z_ema_dev"] + df["z_voldiv"]
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


FACTOR_IMPLEMENTATIONS["exp_zscore_hexa_v2"] = ExpZscoreHexaV2Factor

# --- Agent: 在上方添加新因子 ---


# ═══════════════════════════════════════════════════════════════
#  实验配置
# ═══════════════════════════════════════════════════════════════

EXPERIMENT_MODE = "factor"  # "factor" 或 "strategy"
FACTOR_EXPERIMENTS = ["exp_mean_reversion_10d", "exp_ema_deviation_20d", "exp_volume_price_diverge", "exp_amount_price_diverge", "exp_skewness_60d", "exp_skewness_40d", "exp_skewness_30d", "exp_weighted_skewness", "exp_skew_diverge_combo", "exp_triple_combo", "exp_quad_combo", "exp_penta_combo", "exp_penta_voldiv_combo", "exp_zscore_hexa_v2"]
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
