"""多因子合成：等权、IC加权、最大化IR。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from loguru import logger
from pandas import DataFrame

from src.factor.processor import standardize_zscore


@dataclass
class CombineResult:
    """多因子合成结果。"""

    combined_factor: DataFrame  # ts_code, trade_date, factor_value
    weights: dict[str, float]   # factor_name → weight
    method: str


def _merge_factors(factor_data: dict[str, DataFrame]) -> DataFrame:
    """将多个因子DataFrame合并为宽表。

    Returns:
        DataFrame with ts_code, trade_date, and one column per factor
    """
    merged = None
    for name, fdf in factor_data.items():
        col = fdf[["ts_code", "trade_date", "factor_value"]].copy()
        col.rename(columns={"factor_value": name}, inplace=True)
        if merged is None:
            merged = col
        else:
            merged = merged.merge(col, on=["ts_code", "trade_date"], how="inner")
    return merged


def _standardize_columns(df: DataFrame, columns: list[str]) -> DataFrame:
    """对指定列做截面 z-score 标准化。"""
    result = df.copy()
    for col in columns:
        def _zscore(s):
            std = s.std()
            if std == 0 or np.isnan(std):
                return np.zeros_like(s)
            return (s - s.mean()) / std
        result[col] = result.groupby("trade_date")[col].transform(_zscore)
    return result.reset_index(drop=True)


def combine_equal_weight(
    factor_data: dict[str, DataFrame],
) -> CombineResult:
    """等权合成：各因子标准化后取平均。

    Args:
        factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}

    Returns:
        CombineResult
    """
    names = list(factor_data.keys())
    n = len(names)
    weights = {name: 1.0 / n for name in names}

    merged = _merge_factors(factor_data)
    merged = _standardize_columns(merged, names)

    merged["factor_value"] = merged[names].mean(axis=1)
    return CombineResult(
        combined_factor=merged[["ts_code", "trade_date", "factor_value"]],
        weights=weights,
        method="equal_weight",
    )


def combine_ic_weighted(
    factor_data: dict[str, DataFrame],
    ic_data: dict[str, DataFrame],
    ic_col: str = "rank_ic",
) -> CombineResult:
    """IC加权合成：用历史IC均值作为权重（绝对值归一化）。

    Args:
        factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}
        ic_data: {factor_name: DataFrame[trade_date, rank_ic]}
        ic_col: IC值列名

    Returns:
        CombineResult
    """
    names = list(factor_data.keys())

    # 计算各因子IC均值
    ic_means = {}
    for name in names:
        if name in ic_data and not ic_data[name].empty:
            ic_means[name] = ic_data[name][ic_col].mean()
        else:
            logger.warning(f"因子 {name} 缺少IC数据，权重设为0")
            ic_means[name] = 0.0

    # 绝对值归一化
    abs_sum = sum(abs(v) for v in ic_means.values())
    if abs_sum == 0:
        logger.warning("所有因子IC均值绝对值之和为0，退化为等权")
        weights = {name: 1.0 / len(names) for name in names}
    else:
        weights = {name: abs(ic_means[name]) / abs_sum for name in names}

    merged = _merge_factors(factor_data)
    merged = _standardize_columns(merged, names)

    # 加权平均
    merged["factor_value"] = sum(merged[name] * weights[name] for name in names)
    return CombineResult(
        combined_factor=merged[["ts_code", "trade_date", "factor_value"]],
        weights=weights,
        method="ic_weighted",
    )


def combine_max_ir(
    factor_data: dict[str, DataFrame],
    ic_data: dict[str, DataFrame],
    ic_col: str = "rank_ic",
) -> CombineResult:
    """最大化IR合成：用IC协方差矩阵求解最优权重。

    使用二次规划：
        max  w^T * ic_mean
        s.t. w^T * ic_cov * w = 1, w >= 0

    简化为闭式解：w = ic_cov^{-1} * ic_mean，然后归一化。

    Args:
        factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}
        ic_data: {factor_name: DataFrame[trade_date, rank_ic]}
        ic_col: IC值列名

    Returns:
        CombineResult
    """
    names = list(factor_data.keys())
    n = len(names)

    # 构造IC面板
    ic_panel = {}
    for name in names:
        if name in ic_data and not ic_data[name].empty:
            ic_panel[name] = ic_data[name].set_index("trade_date")[ic_col]

    if len(ic_panel) < 2:
        logger.warning("有效IC数据不足，退化为等权")
        return combine_equal_weight(factor_data)

    ic_df = DataFrame(ic_panel).dropna()
    if len(ic_df) < 20:
        logger.warning(f"IC数据行数不足({len(ic_df)})，退化为IC加权")
        return combine_ic_weighted(factor_data, ic_data, ic_col)

    ic_mean = ic_df.mean().values
    ic_cov = ic_df.cov().values

    # 闭式解
    try:
        inv_cov = np.linalg.inv(ic_cov)
        w = inv_cov @ ic_mean
    except np.linalg.LinAlgError:
        logger.warning("IC协方差矩阵奇异，退化为IC加权")
        return combine_ic_weighted(factor_data, ic_data, ic_col)

    # 只保留正权重并归一化
    w = np.maximum(w, 0)
    w_sum = w.sum()
    if w_sum == 0:
        logger.warning("最优化权重全为0，退化为等权")
        return combine_equal_weight(factor_data)

    w = w / w_sum
    weights = {name: round(float(w[i]), 6) for i, name in enumerate(names)}

    merged = _merge_factors(factor_data)
    merged = _standardize_columns(merged, names)

    merged["factor_value"] = sum(merged[name] * weights[name] for name in names)
    return CombineResult(
        combined_factor=merged[["ts_code", "trade_date", "factor_value"]],
        weights=weights,
        method="max_ir",
    )


class FactorCombiner:
    """多因子合成器。"""

    METHODS = {
        "equal_weight": combine_equal_weight,
        "ic_weighted": combine_ic_weighted,
        "max_ir": combine_max_ir,
    }

    def __init__(
        self,
        factor_names: list[str],
        method: str = "ic_weighted",
    ):
        if method not in self.METHODS:
            raise ValueError(f"未知合成方法: {method}，可选: {list(self.METHODS.keys())}")
        self.factor_names = factor_names
        self.method = method

    def combine(
        self,
        factor_data: dict[str, DataFrame],
        ic_data: dict[str, DataFrame] | None = None,
    ) -> CombineResult:
        """执行因子合成。

        Args:
            factor_data: {factor_name: DataFrame[ts_code, trade_date, factor_value]}
            ic_data: IC数据（ic_weighted/max_ir方法需要）

        Returns:
            CombineResult
        """
        # 筛选目标因子
        selected = {k: v for k, v in factor_data.items() if k in self.factor_names}
        if not selected:
            raise ValueError(f"factor_data 中无目标因子: {self.factor_names}")

        if self.method == "equal_weight":
            return combine_equal_weight(selected)
        elif self.method == "ic_weighted":
            if ic_data is None:
                logger.warning("IC加权需要ic_data，退化为等权")
                return combine_equal_weight(selected)
            return combine_ic_weighted(selected, ic_data)
        elif self.method == "max_ir":
            if ic_data is None:
                logger.warning("最大IR需要ic_data，退化为等权")
                return combine_equal_weight(selected)
            return combine_max_ir(selected, ic_data)
        else:
            raise ValueError(f"未实现的方法: {self.method}")
