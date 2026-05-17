"""因子注册表测试。"""

from pathlib import Path

import pytest

from src.factor.base import BaseFactor, FactorEntry
from src.factor.registry import (
    get_factor,
    get_factor_registry,
    list_factor_names,
    register_factor,
)
from src.factor.predefined import (
    PE_RATIO,
    PB_RATIO,
    PS_RATIO,
    DV_TTM,
    MOMENTUM_1M,
    MOMENTUM_3M,
    REVERSAL_5D,
    VOLATILITY_20D,
    VOLATILITY_60D,
    ROE,
    GROSS_MARGIN,
    NET_MARGIN,
    ACCRUALS,
    TURNOVER_RATE,
    AMIHUD,
    LN_MARKET_CAP,
    REVENUE_GROWTH_YOY,
    PROFIT_GROWTH_YOY,
    ROE_CHANGE,
    RSI_14D,
    MACD_HIST,
    BOLLINGER_PCT,
    NET_MF_AMOUNT_20D,
    LARGE_ORDER_RATIO,
    AVG_AMOUNT_20D,
    VOLUME_RATIO_5D,
)
from src.data.data_map import get_api


EXPECTED_FACTORS = {
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ttm",
    "momentum_1m",
    "momentum_3m",
    "reversal_5d",
    "volatility_20d",
    "volatility_60d",
    "roe",
    "gross_margin",
    "net_margin",
    "accruals",
    "turnover_rate",
    "amihud",
    "ln_market_cap",
    "revenue_growth_yoy",
    "profit_growth_yoy",
    "roe_change",
    "rsi_14d",
    "macd_hist",
    "bollinger_pct",
    "net_mf_amount_20d",
    "large_order_ratio",
    "avg_amount_20d",
    "volume_ratio_5d",
}


class TestRegistry:
    def test_all_factors_registered(self):
        registry = get_factor_registry()
        assert set(registry.keys()) == EXPECTED_FACTORS

    def test_get_factor_by_name(self):
        f = get_factor("pe_ttm")
        assert f.name == "pe_ttm"
        assert f.description == "市盈率（TTM）"

    def test_get_factor_not_found(self):
        with pytest.raises(KeyError, match="未注册的因子"):
            get_factor("nonexistent")

    def test_list_factor_names(self):
        names = list_factor_names()
        assert len(names) == 26

    def test_category_filtering(self):
        registry = get_factor_registry()
        value_factors = {k for k, v in registry.items() if v.category == "value"}
        assert value_factors == {"pe_ttm", "pb", "ps_ttm", "dv_ttm"}


class TestFieldDefinition:
    def test_all_have_formula(self):
        for name, entry in get_factor_registry().items():
            assert entry.formula, f"{name} 缺少公式描述"

    def test_all_have_dependencies(self):
        for name, entry in get_factor_registry().items():
            assert entry.data_dependencies, f"{name} 缺少数据依赖"

    def test_dependencies_reference_valid_apis(self):
        for name, entry in get_factor_registry().items():
            for dep in entry.data_dependencies:
                get_api(dep)


class TestStoragePath:
    def test_pe_ttm_path(self):
        f = get_factor("pe_ttm")
        path = f.get_storage_path(Path("data"))
        assert path == Path("data") / "factor" / "value" / "pe_ttm" / "pe_ttm.parquet"

    def test_momentum_path(self):
        f = get_factor("momentum_1m")
        path = f.get_storage_path(Path("data"))
        assert path == Path("data") / "factor" / "momentum" / "momentum_1m" / "momentum_1m.parquet"

    def test_backtest_report_path(self):
        f = get_factor("roe")
        path = f.get_backtest_report_path(Path("data"))
        assert path == Path("data") / "factor" / "quality" / "roe" / "backtest_report.json"

    def test_growth_factor_path(self):
        f = get_factor("revenue_growth_yoy")
        path = f.get_storage_path(Path("data"))
        assert path == Path("data") / "factor" / "growth" / "revenue_growth_yoy" / "revenue_growth_yoy.parquet"


class TestModuleConstants:
    def test_pe_ttm(self):
        assert PE_RATIO.category == "value"
        assert "daily_basic" in PE_RATIO.data_dependencies

    def test_roe(self):
        assert ROE.category == "quality"
        assert "fina_indicator" in ROE.data_dependencies

    def test_rsi_14d(self):
        assert RSI_14D.category == "technical"
        assert "daily" in RSI_14D.data_dependencies

    def test_revenue_growth(self):
        assert REVENUE_GROWTH_YOY.category == "growth"
        assert "fina_indicator" in REVENUE_GROWTH_YOY.data_dependencies


class TestCategories:
    def test_all_categories(self):
        registry = get_factor_registry()
        categories = {v.category for v in registry.values()}
        assert categories == {
            "value", "momentum", "volatility", "quality",
            "technical", "size", "growth", "capital_flow", "liquidity",
        }
