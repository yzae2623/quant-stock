"""策略注册表测试。"""

from pathlib import Path

import pytest

from src.strategy.base import BaseStrategy, StrategyEntry, Signal, StrategyResult
from src.strategy.registry import (
    get_strategy,
    get_strategy_registry,
    list_strategy_names,
)
from src.strategy.predefined import DUAL_MA, FACTOR_ROTATION


EXPECTED_STRATEGIES = {"dual_ma", "factor_rotation"}


class TestRegistry:
    def test_all_strategies_registered(self):
        registry = get_strategy_registry()
        assert set(registry.keys()) == EXPECTED_STRATEGIES

    def test_get_strategy_by_name(self):
        s = get_strategy("dual_ma")
        assert s.name == "dual_ma"
        assert s.description == "双均线交叉策略"

    def test_get_strategy_not_found(self):
        with pytest.raises(KeyError, match="未注册的策略"):
            get_strategy("nonexistent")

    def test_list_strategy_names(self):
        names = list_strategy_names()
        assert len(names) == 2


class TestStoragePath:
    def test_dual_ma_path(self):
        s = get_strategy("dual_ma")
        path = s.get_storage_path(Path("data"))
        assert path == Path("data") / "strategy" / "dual_ma"

    def test_backtest_report_path(self):
        s = get_strategy("factor_rotation")
        path = s.get_backtest_report_path(Path("data"))
        assert path == Path("data") / "strategy" / "factor_rotation" / "backtest_report.json"


class TestModuleConstants:
    def test_dual_ma(self):
        assert DUAL_MA.name == "dual_ma"

    def test_factor_rotation(self):
        assert FACTOR_ROTATION.name == "factor_rotation"


class TestExistingBaseClass:
    """确保原有的 BaseStrategy / Signal / StrategyResult 未被破坏。"""

    def test_signal_creation(self):
        sig = Signal(trade_date="20240101", ts_code="000001.SZ", direction=1)
        assert sig.direction == 1

    def test_strategy_result_creation(self):
        result = StrategyResult()
        assert result.signals == []

    def test_base_strategy_is_abstract(self):
        with pytest.raises(TypeError):
            BaseStrategy()  # type: ignore
