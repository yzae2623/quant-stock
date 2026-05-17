"""预注册模型定义。"""

from src.model.base import ModelEntry
from src.model.registry import register_model

LINEAR_MULTIFACTOR = register_model(
    ModelEntry(
        name="linear_multifactor",
        description="线性多因子回归模型",
        category="linear",
        features=["pe_ttm", "pb", "momentum_1m", "turnover_rate", "volatility_20d"],
        hyper_params={"fit_intercept": True},
    )
)

XGBOOST_ALPHA = register_model(
    ModelEntry(
        name="xgboost_alpha",
        description="XGBoost多因子选股模型",
        category="ensemble",
        features=["pe_ttm", "pb", "momentum_1m", "turnover_rate", "volatility_20d", "roe"],
        hyper_params={
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
        },
    )
)
