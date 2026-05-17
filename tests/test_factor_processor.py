"""因子预处理测试。"""

import numpy as np
import pandas as pd
import pytest

from src.factor.processor import (
    FactorProcessor,
    standardize_zscore,
    winsorize_mad,
)


def _make_factor_df(n_dates=10, n_stocks=50, seed=42):
    rng = np.random.default_rng(seed)
    dates = [f"2024{m:02d}01" for m in range(1, n_dates + 1)]
    codes = [f"{600000 + i:06d}.SH" for i in range(n_stocks)]
    rows = []
    for d in dates:
        for c in codes:
            rows.append({"ts_code": c, "trade_date": d, "factor_value": rng.normal(10, 3)})
    return pd.DataFrame(rows)


class TestWinsorizeMad:
    def test_no_change_within_range(self):
        df = _make_factor_df()
        result = winsorize_mad(df, n=10)  # very loose threshold
        np.testing.assert_allclose(
            result["factor_value"].values,
            df["factor_value"].values,
            atol=1e-10,
        )

    def test_extreme_values_clipped(self):
        rng = np.random.default_rng(0)
        df = _make_factor_df()
        # inject extreme values
        df.loc[0, "factor_value"] = 9999
        df.loc[1, "factor_value"] = -9999
        result = winsorize_mad(df, n=3)
        assert result["factor_value"].max() < 9999
        assert result["factor_value"].min() > -9999

    def test_output_shape_preserved(self):
        df = _make_factor_df()
        result = winsorize_mad(df)
        assert result.shape == df.shape
        assert list(result.columns) == list(df.columns)


class TestStandardizeZscore:
    def test_mean_approx_zero(self):
        df = _make_factor_df()
        result = standardize_zscore(df)
        for date, group in result.groupby("trade_date"):
            assert abs(group["factor_value"].mean()) < 1e-10

    def test_std_approx_one(self):
        df = _make_factor_df()
        result = standardize_zscore(df)
        for date, group in result.groupby("trade_date"):
            assert abs(group["factor_value"].std() - 1.0) < 0.05


class TestFactorProcessor:
    def test_default_pipeline(self):
        df = _make_factor_df()
        processor = FactorProcessor()
        result = processor.process(df)
        assert not result.empty
        assert "factor_value" in result.columns

    def test_invalid_step_raises(self):
        with pytest.raises(ValueError, match="未知预处理步骤"):
            FactorProcessor(steps=["invalid_step"])

    def test_full_pipeline(self):
        df = _make_factor_df()
        processor = FactorProcessor(steps=["winsorize", "standardize"])
        result = processor.process(df)
        # After standardize, mean per cross-section should be ~0
        for date, group in result.groupby("trade_date"):
            assert abs(group["factor_value"].mean()) < 0.1
