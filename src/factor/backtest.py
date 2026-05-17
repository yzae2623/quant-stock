"""因子回测框架：IC、IR、分层回测。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger
from pandas import DataFrame
from scipy import stats


@dataclass
class FactorReport:
    """单因子回测报告。"""

    factor_name: str
    ic_mean: float = 0.0
    ic_std: float = 0.0
    ir: float = 0.0
    ic_win_rate: float = 0.0
    t_stat: float = 0.0
    ic_count: int = 0
    quantile_returns: dict[str, float] = field(default_factory=dict)
    long_short_annual: float = 0.0


def prepare_factor_data(
    factor_df: DataFrame,
    daily_df: DataFrame,
    forward_days: int = 20,
) -> DataFrame:
    """合并因子值与下期收益率。

    Args:
        factor_df: 包含 ts_code, trade_date, factor_value
        daily_df: 包含 ts_code, trade_date, close（全部股票日线）
        forward_days: 前瞻天数，默认20个交易日

    Returns:
        合并后的 DataFrame，含 factor_value 和 next_return
    """
    # 计算每只股票每期的 forward return
    price = daily_df[["ts_code", "trade_date", "close"]].sort_values(["ts_code", "trade_date"])
    price["fwd_close"] = price.groupby("ts_code")["close"].shift(-forward_days)
    price["next_return"] = (price["fwd_close"] / price["close"]) - 1
    price = price[["ts_code", "trade_date", "next_return"]]

    merged = factor_df.merge(price, on=["ts_code", "trade_date"], how="inner")
    merged = merged.dropna(subset=["factor_value", "next_return"])
    # 去极值：next_return 截断在 ±30%
    merged.loc[merged["next_return"] > 0.30, "next_return"] = 0.30
    merged.loc[merged["next_return"] < -0.30, "next_return"] = -0.30
    return merged


def calc_factor_ic(df: DataFrame) -> DataFrame:
    """逐期计算截面 Rank IC 和 Normal IC。

    Args:
        df: 包含 trade_date, ts_code, factor_value, next_return

    Returns:
        DataFrame with trade_date, normal_ic, rank_ic
    """
    records = []
    for date, group in df.groupby("trade_date"):
        group = group.dropna(subset=["factor_value", "next_return"])
        if len(group) < 30:
            continue
        normal_ic = group["factor_value"].corr(group["next_return"])
        rank_ic, _ = stats.spearmanr(group["factor_value"], group["next_return"])
        records.append({"trade_date": date, "normal_ic": normal_ic, "rank_ic": rank_ic})
    return DataFrame(records)


def calc_factor_report(ic_df: DataFrame, factor_name: str = "") -> FactorReport:
    """从 IC 序列计算汇总指标。"""
    if ic_df.empty:
        return FactorReport(factor_name=factor_name)

    ic_series = ic_df["rank_ic"]
    ic_mean = ic_series.mean()
    ic_std = ic_series.std()
    ir = ic_mean / ic_std if ic_std > 0 else 0.0
    n = len(ic_series)
    t_stat = ic_mean / (ic_std / np.sqrt(n)) if n > 0 and ic_std > 0 else 0.0

    return FactorReport(
        factor_name=factor_name,
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        ir=round(ir, 4),
        ic_win_rate=round((ic_series > 0).sum() / n, 4),
        t_stat=round(t_stat, 4),
        ic_count=n,
    )


def quantile_backtest(
    df: DataFrame,
    n_quantiles: int = 5,
    period_per_year: int = 12,
) -> tuple[DataFrame, dict[str, float]]:
    """分层回测：按因子值分 N 层，计算每层组合平均收益和多空收益。

    Args:
        df: 包含 trade_date, factor_value, next_return
        n_quantiles: 分层数
        period_per_year: 每年期数（月度=12，周度=52，日度=252）

    Returns:
        (分层收益 DataFrame, {q1_annual: ..., long_short_annual: ...})
    """
    results = []
    for date, group in df.groupby("trade_date"):
        group = group.dropna(subset=["factor_value", "next_return"])
        if len(group) < n_quantiles * 5:
            continue
        group = group.sort_values("factor_value")
        try:
            group["quantile"] = pd_qcut(group["factor_value"], n_quantiles)
        except ValueError:
            continue
        for q in range(1, n_quantiles + 1):
            q_ret = group.loc[group["quantile"] == q, "next_return"].mean()
            results.append({"trade_date": date, "quantile": q, "avg_return": q_ret})

    if not results:
        return DataFrame(), {}

    result_df = DataFrame(results)
    pivot = result_df.pivot(index="trade_date", columns="quantile", values="avg_return")

    # 每层年化收益
    quantile_annual = {}
    for q in range(1, n_quantiles + 1):
        if q in pivot.columns:
            mean_ret = pivot[q].mean()
            quantile_annual[f"q{q}_annual"] = round((1 + mean_ret) ** period_per_year - 1, 6)

    # 多空：高减低
    if n_quantiles in pivot.columns and 1 in pivot.columns:
        ls = pivot[n_quantiles] - pivot[1]
        ls_mean = ls.mean()
        quantile_annual["long_short_annual"] = round((1 + ls_mean) ** period_per_year - 1, 6)

    return result_df, quantile_annual


def pd_qcut(series: "pandas.Series", n: int) -> "pandas.Series":
    """安全分位数分组，处理重复值。"""
    import pandas as pd

    try:
        return pd.qcut(series, n, labels=False, duplicates="drop") + 1
    except ValueError:
        return pd.Series(np.nan, index=series.index)


def generate_report(
    report: FactorReport,
    quantile_stats: dict[str, float],
) -> str:
    """生成可读的回测报告文本。"""
    lines = [
        f"{'='*60}",
        f"因子: {report.factor_name}",
        f"{'='*60}",
        f"IC 均值:     {report.ic_mean:>10.4f}",
        f"IC 标准差:   {report.ic_std:>10.4f}",
        f"IR:          {report.ir:>10.4f}",
        f"IC 胜率:     {report.ic_win_rate:>10.2%}",
        f"t 统计量:    {report.t_stat:>10.4f}",
        f"IC 期数:     {report.ic_count:>10d}",
        f"{'-'*60}",
    ]
    for k, v in quantile_stats.items():
        lines.append(f"{k:>18s}: {v:>10.4%}")
    lines.append(f"{'='*60}")
    return "\n".join(lines)


def save_report_json(
    report: FactorReport,
    quantile_stats: dict[str, float],
    output_path: Path,
) -> None:
    """保存报告为 JSON。"""
    data = {
        "factor_name": report.factor_name,
        "ic_mean": report.ic_mean,
        "ic_std": report.ic_std,
        "ir": report.ir,
        "ic_win_rate": report.ic_win_rate,
        "t_stat": report.t_stat,
        "ic_count": report.ic_count,
        "quantile_returns": quantile_stats,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"报告已保存: {output_path}")
