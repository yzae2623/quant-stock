"""预注册策略定义。"""

from src.strategy.base import StrategyEntry
from src.strategy.registry import register_strategy

DUAL_MA = register_strategy(
    StrategyEntry(
        name="dual_ma",
        description="双均线交叉策略",
    )
)

FACTOR_ROTATION = register_strategy(
    StrategyEntry(
        name="factor_rotation",
        description="多因子轮动策略",
    )
)
