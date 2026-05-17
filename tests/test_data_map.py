"""数据地图注册表测试。"""

from pathlib import Path

import pytest

from src.data.data_map import (
    TushareField,
    TushareApiDef,
    get_api,
    get_registry,
    list_api_names,
    register_api,
    DAILY,
    INCOME,
    STOCK_BASIC,
)


class TestRegistry:
    """注册表基本功能。"""

    EXPECTED_APIS = {
        "daily",
        "adj_factor",
        "moneyflow",
        "stk_limit",
        "suspend_d",
        "daily_basic",
        "stock_basic",
        "trade_cal",
        "concept",
        "income",
        "balancesheet",
        "cashflow",
        "forecast",
        "dividend",
        "fina_indicator",
        "index_daily",
        "index_weight",
        "fund_nav",
    }

    def test_all_apis_registered(self):
        registry = get_registry()
        assert set(registry.keys()) == self.EXPECTED_APIS

    def test_get_api_by_name(self):
        api = get_api("daily")
        assert api.api_name == "daily"
        assert api.description == "日线行情"

    def test_get_api_not_found(self):
        with pytest.raises(KeyError, match="未注册的 API"):
            get_api("nonexistent")

    def test_list_api_names(self):
        names = list_api_names()
        assert len(names) == 18
        assert "daily" in names

    def test_category_filtering(self):
        registry = get_registry()
        finance_apis = {k: v for k, v in registry.items() if v.category == "finance"}
        assert set(finance_apis.keys()) == {
            "income",
            "balancesheet",
            "cashflow",
            "forecast",
            "dividend",
            "fina_indicator",
        }


class TestFieldDefinition:
    """字段定义完整性。"""

    def test_no_duplicate_fields(self):
        for name, api_def in get_registry().items():
            field_names = [f.name for f in api_def.fields]
            assert len(field_names) == len(set(field_names)), (
                f"{name} 有重复字段: {[n for n in field_names if field_names.count(n) > 1]}"
            )

    def test_daily_fields(self):
        api = get_api("daily")
        names = {f.name for f in api.fields}
        expected = {
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "change",
            "pct_chg",
            "vol",
            "amount",
        }
        assert names == expected

    def test_required_fields(self):
        api = get_api("daily")
        required = [f.name for f in api.fields if f.required]
        assert required == ["ts_code"]


class TestStoragePath:
    """存储路径生成。"""

    def test_daily_stock_path(self):
        api = get_api("daily")
        path = api.get_storage_path(Path("data/raw"), ts_code="000001.SZ")
        assert path == Path("data/raw") / "market" / "daily" / "000001.SZ.parquet"

    def test_stock_basic_path(self):
        api = get_api("stock_basic")
        path = api.get_storage_path(Path("data/raw"))
        assert path == Path("data/raw") / "basic" / "stock_basic" / "stock_basic.parquet"

    def test_income_stock_path(self):
        api = get_api("income")
        path = api.get_storage_path(Path("data/raw"), ts_code="600519.SH")
        assert path == Path("data/raw") / "finance" / "income" / "600519.SH.parquet"


class TestModuleConstants:
    """模块级常量可直接引用。"""

    def test_daily_constant(self):
        assert DAILY.api_name == "daily"
        assert len(DAILY.fields) == 11

    def test_income_constant(self):
        assert INCOME.api_name == "income"
        assert INCOME.category == "finance"
        assert INCOME.update_freq == "quarterly"

    def test_stock_basic_constant(self):
        assert STOCK_BASIC.update_freq == "static"


class TestCategories:
    """分类完整性。"""

    def test_all_categories_present(self):
        registry = get_registry()
        categories = {v.category for v in registry.values()}
        assert categories == {"market", "basic", "finance", "index", "fund"}

    def test_market_apis(self):
        registry = get_registry()
        market = {k for k, v in registry.items() if v.category == "market"}
        assert market == {"daily", "adj_factor", "moneyflow", "stk_limit", "suspend_d", "daily_basic"}
