"""因子相关性分析：IC相关矩阵、截面相关、冗余检测、热力图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from loguru import logger
from pandas import DataFrame

from src.factor.backtest import calc_factor_ic, prepare_factor_data


def calc_multi_factor_ic_series(
    factor_data: dict[str, DataFrame],
    daily_df: DataFrame,
    forward_days: int = 20,
) -> dict[str, DataFrame]:
    """批量计算多个因子的IC序列。

    Args:
        factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}
        daily_df: 全部股票日线数据，含 close
        forward_days: 前瞻天数

    Returns:
        {factor_name: DataFrame[trade_date, normal_ic, rank_ic]}
    """
    result = {}
    for name, fdf in factor_data.items():
        merged = prepare_factor_data(fdf, daily_df, forward_days=forward_days)
        if merged.empty:
            logger.warning(f"因子 {name} 合并后数据为空")
            continue
        ic_df = calc_factor_ic(merged)
        if ic_df.empty:
            logger.warning(f"因子 {name} IC序列为空")
            continue
        result[name] = ic_df
    return result


def calc_ic_correlation_matrix(
    ic_series_dict: dict[str, DataFrame],
    ic_col: str = "rank_ic",
) -> DataFrame:
    """计算多因子IC序列间的相关矩阵。

    Args:
        ic_series_dict: {factor_name: DataFrame with trade_date, rank_ic}
        ic_col: 用哪列IC值

    Returns:
        相关系数矩阵 DataFrame
    """
    ic_data = {}
    for name, ic_df in ic_series_dict.items():
        series = ic_df.set_index("trade_date")[ic_col]
        ic_data[name] = series

    ic_panel = DataFrame(ic_data)
    return ic_panel.corr()


def calc_factor_rank_correlation(
    factor_data: dict[str, DataFrame],
) -> DataFrame:
    """计算截面因子值之间的Spearman相关矩阵。

    对每个截面日期，计算因子间的秩相关，然后取均值。

    Args:
        factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}

    Returns:
        平均Spearman相关矩阵
    """
    names = list(factor_data.keys())
    n = len(names)
    if n < 2:
        return DataFrame()

    # 合并所有因子到宽表
    merged = None
    for name in names:
        fdf = factor_data[name][["ts_code", "trade_date", "factor_value"]].copy()
        fdf.rename(columns={"factor_value": name}, inplace=True)
        if merged is None:
            merged = fdf
        else:
            merged = merged.merge(fdf, on=["ts_code", "trade_date"], how="inner")

    if merged is None or merged.empty:
        return DataFrame()

    corr_sum = np.zeros((n, n))
    count = 0

    for _, group in merged.groupby("trade_date"):
        cols = [c for c in names if c in group.columns]
        sub = group[cols].dropna()
        if len(sub) < 30:
            continue
        corr = sub.corr(method="spearman").values
        if corr.shape == (n, n):
            corr_sum += corr
            count += 1

    if count == 0:
        return DataFrame()

    avg_corr = corr_sum / count
    return DataFrame(avg_corr, index=names, columns=names)


def detect_redundant_factors(
    corr_matrix: DataFrame,
    threshold: float = 0.7,
) -> list[tuple[str, str, float]]:
    """识别高度相关的因子对。

    Args:
        corr_matrix: 相关系数矩阵
        threshold: 相关性阈值

    Returns:
        [(factor_a, factor_b, corr_value), ...] 按相关性降序
    """
    pairs = []
    names = corr_matrix.columns.tolist()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            val = corr_matrix.iloc[i, j]
            if abs(val) >= threshold:
                pairs.append((names[i], names[j], round(val, 4)))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return pairs


def plot_correlation_heatmap(
    corr_matrix: DataFrame,
    output_path: str | Path | None = None,
    title: str = "因子相关性矩阵",
    figsize: tuple[int, int] = (12, 10),
) -> None:
    """绘制相关性热力图。

    Args:
        corr_matrix: 相关系数矩阵
        output_path: 保存路径，None则不保存
        title: 图表标题
        figsize: 图表尺寸
    """
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.zeros_like(corr_matrix, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title, fontsize=14)
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"热力图已保存: {output_path}")
    plt.close(fig)


def generate_correlation_report(
    corr_matrix: DataFrame,
    redundant_pairs: list[tuple[str, str, float]],
) -> str:
    """生成可读的相关性分析报告。"""
    lines = [
        f"{'='*60}",
        "因子相关性分析报告",
        f"{'='*60}",
        f"因子数量: {len(corr_matrix.columns)}",
        f"高相关阈值: 0.7",
        f"冗余因子对: {len(redundant_pairs)}",
    ]

    if redundant_pairs:
        lines.append(f"\n{'因子A':>20s} | {'因子B':>20s} | {'相关系数':>8s}")
        lines.append("-" * 60)
        for a, b, corr in redundant_pairs:
            lines.append(f"{a:>20s} | {b:>20s} | {corr:>8.4f}")

    lines.append(f"{'='*60}")
    return "\n".join(lines)
