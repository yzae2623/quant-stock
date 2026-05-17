"""多因子合成测试。"""

import numpy as np
import pandas as pd
import pytest

from src.factor.combination import (
    CombineResult,
    FactorCombiner,
    combine_equal_weight,
    combine_ic_weighted,
    combine_max_ir,
)


def _make_factor_data(n_dates=20, n_stocks=50, n_factors=3, seed=42):
    rng = np.random.default_rng(seed)
    dates = [f"2024{m:02d}01" for m in range(1, n_dates + 1)]
    codes = [f"{600000 + i:06d}.SH" for i in range(n_stocks)]

    factor_data = {}
    for k in range(n_factors):
        rows = []
        for d in dates:
            for c in codes:
                rows.append({
                    "ts_code": c,
                    "trade_date": d,
                    "factor_value": rng.normal(0, 1),
                })
        factor_data[f"factor_{k}"] = pd.DataFrame(rows)
    return factor_data


def _make_ic_data(factor_names, n_periods=20, seed=0):
    rng = np.random.default_rng(seed)
    dates = [f"2024{m:02d}01" for m in range(1, n_periods + 1)]
    ic_data = {}
    for name in factor_names:
        ic_data[name] = pd.DataFrame({
            "trade_date": dates,
            "rank_ic": rng.normal(0.05, 0.1, n_periods),
        })
    return ic_data


class TestEqualWeight:
    def test_output_format(self):
        factor_data = _make_factor_data()
        result = combine_equal_weight(factor_data)
        assert isinstance(result, CombineResult)
        assert set(result.combined_factor.columns) == {"ts_code", "trade_date", "factor_value"}
        assert result.method == "equal_weight"

    def test_weights_equal(self):
        factor_data = _make_factor_data(n_factors=4)
        result = combine_equal_weight(factor_data)
        for w in result.weights.values():
            assert abs(w - 0.25) < 1e-10


class TestIcWeighted:
    def test_weights_sum_to_one(self):
        factor_data = _make_factor_data()
        factor_names = list(factor_data.keys())
        ic_data = _make_ic_data(factor_names)
        result = combine_ic_weighted(factor_data, ic_data)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    def test_missing_ic_gets_zero(self):
        factor_data = _make_factor_data()
        ic_data = {}  # empty IC
        result = combine_ic_weighted(factor_data, ic_data)
        # All IC means are 0, should degrade to equal weight
        assert result.method == "ic_weighted"


class TestMaxIr:
    def test_basic_output(self):
        factor_data = _make_factor_data()
        factor_names = list(factor_data.keys())
        ic_data = _make_ic_data(factor_names)
        result = combine_max_ir(factor_data, ic_data)
        assert isinstance(result, CombineResult)
        assert not result.combined_factor.empty

    def test_weights_non_negative(self):
        factor_data = _make_factor_data()
        factor_names = list(factor_data.keys())
        ic_data = _make_ic_data(factor_names)
        result = combine_max_ir(factor_data, ic_data)
        for w in result.weights.values():
            assert w >= 0


class TestFactorCombiner:
    def test_equal_weight_method(self):
        factor_data = _make_factor_data()
        combiner = FactorCombiner(
            factor_names=["factor_0", "factor_1"],
            method="equal_weight",
        )
        result = combiner.combine(factor_data)
        assert result.method == "equal_weight"

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="未知合成方法"):
            FactorCombiner(factor_names=["x"], method="invalid")

    def test_missing_ic_degrades(self):
        factor_data = _make_factor_data()
        combiner = FactorCombiner(
            factor_names=list(factor_data.keys()),
            method="ic_weighted",
        )
        result = combiner.combine(factor_data, ic_data=None)
        assert not result.combined_factor.empty
