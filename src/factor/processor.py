"""因子预处理流水线：去极值、标准化、中性化。"""

from __future__ import annotations

import numpy as np
from loguru import logger
from pandas import DataFrame, concat


def winsorize_mad(
    df: DataFrame,
    n: float = 3.0,
    factor_col: str = "factor_value",
) -> DataFrame:
    """MAD法去极值（截面）。

    对每个 trade_date 截面，将偏离中位数超过 n*MAD 的值截断到边界。
    MAD = 1.4826 * median(|x - median(x)|)
    """
    result = df.copy()

    def _clip(s):
        median = s.median()
        mad = 1.4826 * (s - median).abs().median()
        if mad == 0:
            return s
        return s.clip(median - n * mad, median + n * mad)

    result[factor_col] = result.groupby("trade_date")[factor_col].transform(_clip)
    return result.reset_index(drop=True)


def standardize_zscore(
    df: DataFrame,
    factor_col: str = "factor_value",
) -> DataFrame:
    """截面 z-score 标准化。

    对每个 trade_date 截面做 (x - mean) / std。
    """
    result = df.copy()

    def _zscore(s):
        std = s.std()
        if std == 0 or np.isnan(std):
            return np.zeros_like(s)
        return (s - s.mean()) / std

    result[factor_col] = result.groupby("trade_date")[factor_col].transform(_zscore)
    return result.reset_index(drop=True)


def neutralize_industry(
    df: DataFrame,
    industry_map: DataFrame,
    factor_col: str = "factor_value",
) -> DataFrame:
    """行业中性化（截面虚拟变量回归取残差）。"""
    from sklearn.linear_model import LinearRegression

    merged = df.merge(industry_map[["ts_code", "industry"]], on="ts_code", how="left")
    industries = merged["industry"].dropna().unique()
    if len(industries) == 0:
        logger.warning("行业信息为空，跳过行业中性化")
        return df.copy()

    industry_dummies = (
        merged["industry"].str.get_dummies()
        if len(industries) > 1
        else merged["industry"]
    )
    merged = merged.join(industry_dummies)
    dummy_cols = list(industry_dummies.columns)

    result_parts = []
    for _date, group in merged.groupby("trade_date"):
        valid = group.dropna(subset=[factor_col] + dummy_cols)
        if len(valid) < len(dummy_cols) + 2:
            result_parts.append(group[["ts_code", "trade_date", factor_col]])
            continue
        X = valid[dummy_cols].values
        y = valid[factor_col].values
        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)
        valid = valid.copy()
        valid[factor_col] = y - model.predict(X)
        result_parts.append(valid[["ts_code", "trade_date", factor_col]])

    return concat(result_parts, ignore_index=True) if result_parts else df.copy()


def neutralize_market_cap(
    df: DataFrame,
    cap_data: DataFrame,
    factor_col: str = "factor_value",
) -> DataFrame:
    """市值中性化（截面对 ln(market_cap) 回归取残差）。"""
    from sklearn.linear_model import LinearRegression

    cap_data = cap_data[["ts_code", "trade_date", "total_mv"]].copy()
    cap_data["ln_mv"] = np.log(cap_data["total_mv"].clip(lower=1))

    merged = df.merge(cap_data[["ts_code", "trade_date", "ln_mv"]], on=["ts_code", "trade_date"], how="left")

    result_parts = []
    for _date, group in merged.groupby("trade_date"):
        valid = group.dropna(subset=[factor_col, "ln_mv"])
        if len(valid) < 3:
            result_parts.append(group[["ts_code", "trade_date", factor_col]])
            continue
        X = valid[["ln_mv"]].values
        y = valid[factor_col].values
        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)
        valid = valid.copy()
        valid[factor_col] = y - model.predict(X)
        result_parts.append(valid[["ts_code", "trade_date", factor_col]])

    return concat(result_parts, ignore_index=True) if result_parts else df.copy()


class FactorProcessor:
    """因子预处理流水线。"""

    STEPS = {
        "winsorize": winsorize_mad,
        "standardize": standardize_zscore,
        "neutralize_industry": neutralize_industry,
        "neutralize_market_cap": neutralize_market_cap,
    }

    def __init__(
        self,
        steps: list[str] | None = None,
        mad_threshold: float = 3.0,
    ):
        if steps is None:
            steps = ["winsorize", "standardize"]
        for s in steps:
            if s not in self.STEPS:
                raise ValueError(f"未知预处理步骤: {s}，可选: {list(self.STEPS.keys())}")
        self.steps = steps
        self.mad_threshold = mad_threshold

    def process(
        self,
        factor_df: DataFrame,
        industry_map: DataFrame | None = None,
        cap_data: DataFrame | None = None,
    ) -> DataFrame:
        """按顺序执行预处理流水线。"""
        result = factor_df.copy()

        for step in self.steps:
            if step == "winsorize":
                result = winsorize_mad(result, n=self.mad_threshold)
            elif step == "standardize":
                result = standardize_zscore(result)
            elif step == "neutralize_industry":
                if industry_map is None:
                    logger.warning("缺少 industry_map，跳过行业中性化")
                    continue
                result = neutralize_industry(result, industry_map)
            elif step == "neutralize_market_cap":
                if cap_data is None:
                    logger.warning("缺少 cap_data，跳过市值中性化")
                    continue
                result = neutralize_market_cap(result, cap_data)

        return result.reset_index(drop=True)
