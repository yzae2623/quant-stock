from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from pandas import DataFrame


@dataclass
class StrategyEntry:
    """策略注册表条目。"""

    name: str  # 策略标识
    description: str  # 中文描述
    storage_subdir: str = ""  # 存储子目录，留空则用 name
    backtest_report_path: str = ""  # 回测报告路径

    def get_storage_path(self, base_dir: Path) -> Path:
        subdir = self.storage_subdir or self.name
        path = base_dir / "strategy" / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_backtest_report_path(self, base_dir: Path) -> Path:
        if self.backtest_report_path:
            return Path(self.backtest_report_path)
        return self.get_storage_path(base_dir) / "backtest_report.json"


@dataclass
class Signal:
    """交易信号。"""
    trade_date: str
    ts_code: str
    direction: int  # 1=买入, -1=卖出, 0=持有
    price: float = 0.0
    weight: float = 1.0  # 仓位权重
    reason: str = ""


@dataclass
class StrategyResult:
    """策略运行结果。"""
    signals: list[Signal] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class BaseStrategy(ABC):
    """策略基类，所有策略继承此类。"""

    def __init__(self, name: str = "base"):
        self.name = name
        self.params: dict = {}

    @abstractmethod
    def generate_signals(self, data: DataFrame) -> StrategyResult:
        """根据数据生成交易信号。

        Args:
            data: 包含行情数据的 DataFrame，需含 trade_date, open, high, low, close, vol 等列

        Returns:
            StrategyResult 包含信号列表和元数据
        """
        ...

    def set_params(self, **kwargs) -> None:
        self.params.update(kwargs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
