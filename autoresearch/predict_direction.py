"""用六因子组合的原始子信号预测沪深300指数未来3个月涨跌方向。

核心思路：不做截面z-score，而是先对每只股票计算原始子信号，
然后在市场层面取截面均值，最后对市场级信号做时间序列标准化。

用法:
    python autoresearch/predict_direction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

CACHE_DIR = Path(project_root) / "data" / "raw" / "autoresearch_cache"
FORWARD_DAYS = 60  # ~3个月交易日
ZSCORE_WINDOW = 120  # 时间序列z-score的回溯窗口


def compute_sub_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """计算每只股票每日的6个原始子信号，返回包含所有子信号的 DataFrame。"""
    df = daily[["ts_code", "trade_date", "close", "amount"]].copy()
    df = df.sort_values(["ts_code", "trade_date"])

    df["ret"] = df.groupby("ts_code")["close"].pct_change()

    # 偏度信号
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

    # 量价背离
    df["ret_10"] = df.groupby("ts_code")["close"].pct_change(10)
    df["amt_chg"] = df.groupby("ts_code")["amount"].pct_change(10)
    df["diverge"] = -df.groupby("ts_code").apply(
        lambda g: g["ret_10"].rolling(20, min_periods=15).corr(g["amt_chg"])
    ).reset_index(level=0, drop=True)

    # 波动率-成交额背离
    df["vol5"] = df.groupby("ts_code")["ret"].transform(
        lambda x: x.rolling(5, min_periods=5).std()
    )
    df["vol_chg"] = df.groupby("ts_code")["vol5"].pct_change(10)
    df["voldiv"] = -df.groupby("ts_code").apply(
        lambda g: g["vol_chg"].rolling(20, min_periods=15).corr(g["amt_chg"])
    ).reset_index(level=0, drop=True)

    # EMA偏离
    ema20 = df.groupby("ts_code")["close"].transform(
        lambda x: x.ewm(span=20, adjust=False).mean()
    )
    df["ema_dev"] = -(df["close"] - ema20) / ema20.replace(0, np.nan)

    return df


def aggregate_to_market(df: pd.DataFrame) -> pd.DataFrame:
    """将个股子信号聚合为市场级别：每天取所有股票的截面均值。"""
    sub_signals = ["skew30", "skew60", "wskew", "diverge", "ema_dev", "voldiv"]
    agg = df.groupby("trade_date")[sub_signals].mean().reset_index()

    # 时间序列 z-score 标准化（用120日滚动窗口）
    z_agg_cols = []
    for col in sub_signals:
        z_col = f"z_{col}"
        rolling_mean = agg[col].rolling(ZSCORE_WINDOW, min_periods=60).mean()
        rolling_std = agg[col].rolling(ZSCORE_WINDOW, min_periods=60).std()
        agg[z_col] = (agg[col] - rolling_mean) / rolling_std.replace(0, np.nan)
        z_agg_cols.append(z_col)

    # 等权求和
    agg["market_signal"] = agg[z_agg_cols].sum(axis=1)
    return agg[["trade_date", "market_signal"] + sub_signals + z_agg_cols].dropna(subset=["market_signal"])


def compute_forward_returns(index_daily: pd.DataFrame) -> pd.DataFrame:
    """计算 HS300 指数 3 个月前瞻收益。"""
    idx = index_daily[["trade_date", "close"]].copy()
    idx = idx.sort_values("trade_date").reset_index(drop=True)
    idx["fwd_close"] = idx["close"].shift(-FORWARD_DAYS)
    idx["forward_ret"] = idx["fwd_close"] / idx["close"] - 1
    idx["actual_dir"] = (idx["forward_ret"] > 0).astype(int)
    return idx


def weekly_sample(dates: pd.Series) -> list[str]:
    """取每周最后一个交易日（周五或该周最后交易日）。"""
    df = pd.DataFrame({"trade_date": dates})
    df["dt"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    df["year_week"] = df["dt"].dt.strftime("%Y-%U")
    return df.groupby("year_week")["trade_date"].last().tolist()


def main():
    print("加载数据...")
    daily = pd.read_parquet(CACHE_DIR / "daily.parquet")
    index_daily = pd.read_parquet(CACHE_DIR / "index_daily.parquet")
    constituents = pd.read_parquet(CACHE_DIR / "constituents.parquet")["ts_code"].tolist()

    print(f"daily: {daily['trade_date'].min()} ~ {daily['trade_date'].max()}, {len(daily)} rows")
    print(f"index_daily: {index_daily['trade_date'].min()} ~ {index_daily['trade_date'].max()}, {len(index_daily)} rows")

    daily = daily[daily["ts_code"].isin(constituents)]

    print("计算子信号...")
    df = compute_sub_signals(daily)

    print("聚合市场信号（截面均值 + 时间序列z-score）...")
    market = aggregate_to_market(df)
    print(f"market_signal: {market['trade_date'].min()} ~ {market['trade_date'].max()}")
    print(f"信号统计: mean={market['market_signal'].mean():.4f}, std={market['market_signal'].std():.4f}")

    print("计算前瞻收益...")
    fwd = compute_forward_returns(index_daily)

    # 合并
    merged = market.merge(fwd[["trade_date", "forward_ret", "actual_dir"]], on="trade_date", how="inner")
    merged = merged.dropna(subset=["forward_ret"])
    merged["pred_dir"] = (merged["market_signal"] > 0).astype(int)
    merged["correct"] = (merged["pred_dir"] == merged["actual_dir"]).astype(int)

    # 周度采样
    weekly_dates = weekly_sample(merged["trade_date"])
    weekly = merged[merged["trade_date"].isin(weekly_dates)].copy()

    # 只保留 2025 和 2026
    weekly = weekly[weekly["trade_date"].str[:4].isin(["2025", "2026"])].copy()

    print("\n" + "=" * 90)
    print(f"{'date':<12} {'signal':>10} {'pred':>6} {'fwd_3m_ret':>12} {'actual':>6} {'hit':>6}")
    print("-" * 90)

    results = {}
    for year in ["2025", "2026"]:
        year_df = weekly[weekly["trade_date"].str[:4] == year]
        if year_df.empty:
            continue

        for _, row in year_df.iterrows():
            pred = "UP" if row["pred_dir"] == 1 else "DN"
            actual = "UP" if row["actual_dir"] == 1 else "DN"
            mark = "V" if row["correct"] == 1 else "X"
            print(f"{row['trade_date']:<12} {row['market_signal']:>10.4f} {pred:>6} {row['forward_ret']:>11.2%} {actual:>6} {mark:>6}")

        wins = int(year_df["correct"].sum())
        total = len(year_df)
        results[year] = {"win_rate": wins / total, "wins": wins, "total": total}

    # 全时期
    all_wins = int(weekly["correct"].sum())
    all_total = len(weekly)
    results["ALL"] = {"win_rate": all_wins / all_total, "wins": all_wins, "total": all_total}

    print("-" * 90)
    print(f"\n{'='*50}")
    print("SUMMARY: Weekly Direction Win Rate (3-month forward)")
    print(f"{'='*50}")
    for year in ["2025", "2026", "ALL"]:
        if year in results:
            r = results[year]
            print(f"  {year}: {r['win_rate']:.1%} ({r['wins']}/{r['total']})")

    # 当前最新信号
    latest = market.iloc[-1]
    print(f"\nLatest signal ({latest['trade_date']}): {latest['market_signal']:.4f}")
    print(f"Current prediction: {'BULLISH' if latest['market_signal'] > 0 else 'BEARISH'}")


if __name__ == "__main__":
    main()
