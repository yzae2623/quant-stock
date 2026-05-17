"""模型注册表测试。"""

from pathlib import Path

import pytest

from src.model.base import BaseModel, ModelEntry
from src.model.registry import (
    get_model,
    get_model_registry,
    list_model_names,
)
from src.model.predefined import LINEAR_MULTIFACTOR, XGBOOST_ALPHA
from src.factor.registry import get_factor


EXPECTED_MODELS = {"linear_multifactor", "xgboost_alpha"}


class TestRegistry:
    def test_all_models_registered(self):
        registry = get_model_registry()
        assert set(registry.keys()) == EXPECTED_MODELS

    def test_get_model_by_name(self):
        m = get_model("linear_multifactor")
        assert m.name == "linear_multifactor"
        assert m.description == "线性多因子回归模型"

    def test_get_model_not_found(self):
        with pytest.raises(KeyError, match="未注册的模型"):
            get_model("nonexistent")

    def test_list_model_names(self):
        names = list_model_names()
        assert len(names) == 2

    def test_category_filtering(self):
        registry = get_model_registry()
        ensemble = {k for k, v in registry.items() if v.category == "ensemble"}
        assert ensemble == {"xgboost_alpha"}


class TestFeatureDeps:
    def test_features_reference_valid_factors(self):
        """模型的 features 必须引用因子注册表中已注册的因子。"""
        for name, entry in get_model_registry().items():
            for feat in entry.features:
                get_factor(feat)  # 不抛异常即通过

    def test_linear_features(self):
        m = get_model("linear_multifactor")
        assert len(m.features) == 5

    def test_xgboost_features(self):
        m = get_model("xgboost_alpha")
        assert len(m.features) == 6
        assert "roe" in m.features


class TestStoragePath:
    def test_linear_path(self):
        m = get_model("linear_multifactor")
        path = m.get_storage_path(Path("data"))
        assert path == Path("data") / "model" / "linear" / "linear_multifactor" / "linear_multifactor.pkl"

    def test_xgboost_path(self):
        m = get_model("xgboost_alpha")
        path = m.get_storage_path(Path("data"))
        assert path == Path("data") / "model" / "ensemble" / "xgboost_alpha" / "xgboost_alpha.pkl"

    def test_backtest_report_path(self):
        m = get_model("xgboost_alpha")
        path = m.get_backtest_report_path(Path("data"))
        assert path == Path("data") / "model" / "ensemble" / "xgboost_alpha" / "backtest_report.json"


class TestModuleConstants:
    def test_linear(self):
        assert LINEAR_MULTIFACTOR.category == "linear"
        assert LINEAR_MULTIFACTOR.hyper_params == {"fit_intercept": True}

    def test_xgboost(self):
        assert XGBOOST_ALPHA.category == "ensemble"
        assert XGBOOST_ALPHA.hyper_params["n_estimators"] == 200
