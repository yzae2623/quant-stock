"""因子计算实现：每个因子一个 BaseFactor 子类。"""

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from src.factor.base import BaseFactor


# ── value（价值）──────────────────────────────────────────


class PeTtmFactor(BaseFactor):
    """市盈率 TTM，直接从 daily_basic 取值。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "pe_ttm"]].copy()
        db.rename(columns={"pe_ttm": "factor_value"}, inplace=True)
        return db


class PbFactor(BaseFactor):
    """市净率，直接从 daily_basic 取值。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "pb"]].copy()
        db.rename(columns={"pb": "factor_value"}, inplace=True)
        return db


class PsTtmFactor(BaseFactor):
    """市销率 TTM，直接从 daily_basic 取值。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "ps_ttm"]].copy()
        db.rename(columns={"ps_ttm": "factor_value"}, inplace=True)
        return db


class DvTtmFactor(BaseFactor):
    """股息率 TTM，直接从 daily_basic 取值。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "dv_ttm"]].copy()
        db.rename(columns={"dv_ttm": "factor_value"}, inplace=True)
        return db


# ── momentum（动量）───────────────────────────────────────


class Momentum1mFactor(BaseFactor):
    """1月动量（20日涨幅）。A股短期以反转为主。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["factor_value"] = df.groupby("ts_code")["close"].pct_change(20)
        return df[["ts_code", "trade_date", "factor_value"]]


class Momentum3mFactor(BaseFactor):
    """3月动量（60日涨幅）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["factor_value"] = df.groupby("ts_code")["close"].pct_change(60)
        return df[["ts_code", "trade_date", "factor_value"]]


class Reversal5dFactor(BaseFactor):
    """5日反转因子。高值看涨（短期反转效应）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["factor_value"] = -df.groupby("ts_code")["close"].pct_change(5)
        return df[["ts_code", "trade_date", "factor_value"]]


# ── volatility（波动率）───────────────────────────────────


class Volatility20dFactor(BaseFactor):
    """20日已实现波动率（年化）。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["daily_ret"] = df.groupby("ts_code")["close"].pct_change()
        df["factor_value"] = (
            df.groupby("ts_code")["daily_ret"].transform(
                lambda x: x.rolling(20).std() * np.sqrt(252)
            )
        )
        return df[["ts_code", "trade_date", "factor_value"]]


class Volatility60dFactor(BaseFactor):
    """60日已实现波动率（年化）。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["daily_ret"] = df.groupby("ts_code")["close"].pct_change()
        df["factor_value"] = (
            df.groupby("ts_code")["daily_ret"].transform(
                lambda x: x.rolling(60).std() * np.sqrt(252)
            )
        )
        return df[["ts_code", "trade_date", "factor_value"]]


# ── quality（质量）────────────────────────────────────────


class RoeFactor(BaseFactor):
    """净资产收益率(ROE)，加权平均。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "roe_waa"]].copy()
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        fi.rename(columns={"ann_date": "trade_date", "roe_waa": "factor_value"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]]


class GrossMarginFactor(BaseFactor):
    """毛利率。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "grossprofit_margin"]].copy()
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        fi.rename(columns={"ann_date": "trade_date", "grossprofit_margin": "factor_value"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]]


class NetMarginFactor(BaseFactor):
    """净利率。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "netprofit_margin"]].copy()
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        fi.rename(columns={"ann_date": "trade_date", "netprofit_margin": "factor_value"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]]


class AccrualsFactor(BaseFactor):
    """应计利润 = (净利润 - 经营净现金流) / 总资产。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        income = data["income"][["ts_code", "end_date", "ann_date", "n_income"]].copy()
        cashflow = data["cashflow"][["ts_code", "end_date", "n_cashflow_act"]].copy()
        bs = data["balancesheet"][["ts_code", "end_date", "total_assets"]].copy()

        merged = income.merge(cashflow, on=["ts_code", "end_date"], how="inner")
        merged = merged.merge(bs, on=["ts_code", "end_date"], how="inner")
        merged["factor_value"] = (merged["n_income"] - merged["n_cashflow_act"]) / merged["total_assets"]
        merged.rename(columns={"ann_date": "trade_date"}, inplace=True)
        merged = merged.sort_values(["ts_code", "trade_date"]).drop_duplicates(
            subset=["ts_code", "end_date"]
        )
        return merged[["ts_code", "trade_date", "factor_value"]]


# ── technical（技术）──────────────────────────────────────


class TurnoverRateFactor(BaseFactor):
    """换手率。低值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "turnover_rate"]].copy()
        db.rename(columns={"turnover_rate": "factor_value"}, inplace=True)
        return db


class AmihudFactor(BaseFactor):
    """Amihud 非流动性指标（20日均值）。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["daily_ret"] = df.groupby("ts_code")["close"].pct_change()
        df["amihud_daily"] = df["daily_ret"].abs() / df["amount"]
        df["factor_value"] = df.groupby("ts_code")["amihud_daily"].transform(
            lambda x: x.rolling(20).mean()
        )
        return df[["ts_code", "trade_date", "factor_value"]]


# ── size（规模）───────────────────────────────────────────


class LnMarketCapFactor(BaseFactor):
    """对数总市值。小值看涨（小市值效应）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        db = data["daily_basic"][["ts_code", "trade_date", "total_mv"]].copy()
        db["factor_value"] = np.log(db["total_mv"])
        return db[["ts_code", "trade_date", "factor_value"]]


# ── growth（成长）─────────────────────────────────────────


class RevenueGrowthYoyFactor(BaseFactor):
    """营收同比增速。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "or_yoy"]].copy()
        fi = fi.dropna(subset=["or_yoy"])
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        fi.rename(columns={"ann_date": "trade_date", "or_yoy": "factor_value"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]]


class ProfitGrowthYoyFactor(BaseFactor):
    """净利润同比增速。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "profit_yoy"]].copy()
        fi = fi.dropna(subset=["profit_yoy"])
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        fi.rename(columns={"ann_date": "trade_date", "profit_yoy": "factor_value"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]]


class RoeChangeFactor(BaseFactor):
    """ROE同比变化（当前ROE - 去年同期ROE）。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        fi = data["fina_indicator"][["ts_code", "ann_date", "end_date", "roe_waa"]].copy()
        fi = fi.dropna(subset=["roe_waa"])
        fi = fi.sort_values(["ts_code", "ann_date"]).drop_duplicates(subset=["ts_code", "end_date"])
        # 提取年份和季度用于同比
        fi["year"] = fi["end_date"].str[:4].astype(int)
        fi["quarter"] = fi["end_date"].str[4:6]
        fi = fi.sort_values(["ts_code", "end_date"])
        fi["roe_lag4"] = fi.groupby("ts_code")["roe_waa"].shift(4)
        fi["factor_value"] = fi["roe_waa"] - fi["roe_lag4"]
        fi.rename(columns={"ann_date": "trade_date"}, inplace=True)
        return fi[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


# ── technical（扩展）──────────────────────────────────────


class Rsi14dFactor(BaseFactor):
    """14日相对强弱指标。A股常用于反转（低RSI看涨）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])

        def _calc_rsi(group):
            delta = group["close"].diff()
            gain = delta.clip(lower=0)
            loss = (-delta).clip(lower=0)
            avg_gain = gain.rolling(14, min_periods=14).mean()
            avg_loss = loss.rolling(14, min_periods=14).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            group["factor_value"] = 100 - (100 / (1 + rs))
            return group

        df = df.groupby("ts_code", group_keys=False).apply(_calc_rsi)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


class MacdHistFactor(BaseFactor):
    """MACD柱状图（DIF - DEA）。DIF=EMA12-EMA26, DEA=EMA9(DIF)。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])

        def _calc_macd(group):
            ema12 = group["close"].ewm(span=12, adjust=False).mean()
            ema26 = group["close"].ewm(span=26, adjust=False).mean()
            dif = ema12 - ema26
            dea = dif.ewm(span=9, adjust=False).mean()
            group["factor_value"] = dif - dea
            return group

        df = df.groupby("ts_code", group_keys=False).apply(_calc_macd)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


class BollingerPctFactor(BaseFactor):
    """布林带%b指标（收盘价在布林带中的位置）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "close"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])

        def _calc_boll(group):
            sma = group["close"].rolling(20, min_periods=20).mean()
            std = group["close"].rolling(20, min_periods=20).std()
            upper = sma + 2 * std
            lower = sma - 2 * std
            width = upper - lower
            group["factor_value"] = (group["close"] - lower) / width.replace(0, np.nan)
            return group

        df = df.groupby("ts_code", group_keys=False).apply(_calc_boll)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


# ── capital_flow（资金流）─────────────────────────────────


class NetMfAmount20dFactor(BaseFactor):
    """20日净流入均值。高值看涨。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["moneyflow"][["ts_code", "trade_date", "net_mf_amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["factor_value"] = df.groupby("ts_code")["net_mf_amount"].transform(
            lambda x: x.rolling(20, min_periods=15).mean()
        )
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


class LargeOrderRatioFactor(BaseFactor):
    """大单成交占比。高值看涨（大单活跃）。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["moneyflow"][
            ["ts_code", "trade_date", "buy_lg_amount", "sell_lg_amount",
             "buy_sm_amount", "sell_sm_amount"]
        ].copy()
        df["lg_total"] = df["buy_lg_amount"].fillna(0) + df["sell_lg_amount"].fillna(0)
        df["sm_total"] = df["buy_sm_amount"].fillna(0) + df["sell_sm_amount"].fillna(0)
        df["all_total"] = df["lg_total"] + df["sm_total"]
        df["factor_value"] = df["lg_total"] / df["all_total"].replace(0, np.nan)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


# ── liquidity（流动性）───────────────────────────────────


class AvgAmount20dFactor(BaseFactor):
    """20日平均成交额（取对数）。低值可能存在流动性溢价。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "amount"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["factor_value"] = df.groupby("ts_code")["amount"].transform(
            lambda x: x.rolling(20, min_periods=15).mean()
        )
        df["factor_value"] = np.log(df["factor_value"].clip(lower=1))
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


class VolumeRatio5dFactor(BaseFactor):
    """5日量比（当日成交量 / 前5日均量）。高值表示放量。"""

    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        df = data["daily"][["ts_code", "trade_date", "vol"]].copy()
        df = df.sort_values(["ts_code", "trade_date"])
        df["vol_ma5"] = df.groupby("ts_code")["vol"].transform(
            lambda x: x.rolling(5, min_periods=5).mean()
        )
        df["factor_value"] = df["vol"] / df["vol_ma5"].replace(0, np.nan)
        return df[["ts_code", "trade_date", "factor_value"]].dropna(subset=["factor_value"])


# ── 因子名 → 计算类映射 ───────────────────────────────────

FACTOR_IMPLEMENTATIONS: dict[str, type[BaseFactor]] = {
    "pe_ttm": PeTtmFactor,
    "pb": PbFactor,
    "ps_ttm": PsTtmFactor,
    "dv_ttm": DvTtmFactor,
    "momentum_1m": Momentum1mFactor,
    "momentum_3m": Momentum3mFactor,
    "reversal_5d": Reversal5dFactor,
    "volatility_20d": Volatility20dFactor,
    "volatility_60d": Volatility60dFactor,
    "roe": RoeFactor,
    "gross_margin": GrossMarginFactor,
    "net_margin": NetMarginFactor,
    "accruals": AccrualsFactor,
    "turnover_rate": TurnoverRateFactor,
    "amihud": AmihudFactor,
    "ln_market_cap": LnMarketCapFactor,
    "revenue_growth_yoy": RevenueGrowthYoyFactor,
    "profit_growth_yoy": ProfitGrowthYoyFactor,
    "roe_change": RoeChangeFactor,
    "rsi_14d": Rsi14dFactor,
    "macd_hist": MacdHistFactor,
    "bollinger_pct": BollingerPctFactor,
    "net_mf_amount_20d": NetMfAmount20dFactor,
    "large_order_ratio": LargeOrderRatioFactor,
    "avg_amount_20d": AvgAmount20dFactor,
    "volume_ratio_5d": VolumeRatio5dFactor,
}


def get_factor_class(name: str) -> type[BaseFactor]:
    if name not in FACTOR_IMPLEMENTATIONS:
        raise KeyError(f"未实现的因子: {name}，已实现: {list(FACTOR_IMPLEMENTATIONS.keys())}")
    return FACTOR_IMPLEMENTATIONS[name]
