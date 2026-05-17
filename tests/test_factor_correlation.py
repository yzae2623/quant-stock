"""因子相关性分析测试。"""

import numpy as np
import pandas as pd
import pytest

from src.factor.correlation import (
    calc_factor_rank_correlation,
    calc_ic_correlation_matrix,
    detect_redundant_factors,
    generate_correlation_report,
)


def _make_factor_pair(n_dates=20, n_stocks=100, corr=0.8, seed=42):
    rng = np.random.default_rng(seed)
    dates = [f"2024{m:02d}01" for m in range(1, n_dates + 1)]
    codes = [f"{600000 + i:06d}.SH" for i in range(n_stocks)]

    data_a, data_b = {}, {}
    for d in dates:
        a = rng.normal(0, 1, n_stocks)
        b = corr * a + (1 - corr) * rng.normal(0, 1, n_stocks)
        data_a[d] = a
        data_b[d] = b

    dfs = {}
    for name, data in [("factor_a", data_a), ("factor_b", data_b)]:
        rows = []
        for d in dates:
            for i, c in enumerate(codes):
                rows.append({"ts_code": c, "trade_date": d, "factor_value": data[d][i]})
        dfs[name] = pd.DataFrame(rows)
    return dfs


class TestFactorRankCorrelation:
    def test_high_correlation_detected(self):
        dfs = _make_factor_pair(corr=0.9)
        corr_matrix = calc_factor_rank_correlation(dfs)
        assert not corr_matrix.empty
        assert corr_matrix.loc["factor_a", "factor_b"] > 0.7

    def test_low_correlation(self):
        dfs = _make_factor_pair(corr=0.1)
        corr_matrix = calc_factor_rank_correlation(dfs)
        assert abs(corr_matrix.loc["factor_a", "factor_b"]) < 0.5

    def test_diagonal_is_one(self):
        dfs = _make_factor_pair()
        corr_matrix = calc_factor_rank_correlation(dfs)
        for name in corr_matrix.columns:
            assert abs(corr_matrix.loc[name, name] - 1.0) < 1e-10


class TestIcCorrelationMatrix:
    def test_basic_shape(self):
        # Create fake IC series
        rng = np.random.default_rng(0)
        dates = [f"2024{m:02d}01" for m in range(1, 25)]
        ic_dict = {}
        for name in ["f1", "f2", "f3"]:
            ic_dict[name] = pd.DataFrame({
                "trade_date": dates,
                "rank_ic": rng.normal(0.05, 0.1, len(dates)),
            })
        corr = calc_ic_correlation_matrix(ic_dict)
        assert corr.shape == (3, 3)


class TestDetectRedundantFactors:
    def test_redundant_pairs_found(self):
        dfs = _make_factor_pair(corr=0.95)
        corr_matrix = calc_factor_rank_correlation(dfs)
        pairs = detect_redundant_factors(corr_matrix, threshold=0.7)
        assert len(pairs) >= 1

    def test_no_redundant_pairs(self):
        dfs = _make_factor_pair(corr=0.1)
        corr_matrix = calc_factor_rank_correlation(dfs)
        pairs = detect_redundant_factors(corr_matrix, threshold=0.7)
        assert len(pairs) == 0


class TestGenerateReport:
    def test_report_content(self):
        corr = pd.DataFrame(
            {"a": [1.0, 0.8], "b": [0.8, 1.0]},
            index=["a", "b"],
        )
        pairs = [("a", "b", 0.8)]
        report = generate_correlation_report(corr, pairs)
        assert "因子相关性分析报告" in report
        assert "冗余因子对: 1" in report
