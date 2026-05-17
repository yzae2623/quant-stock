"""模型层：注册表条目 dataclass + 抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from pandas import DataFrame, Series


@dataclass
class ModelEntry:
    """模型注册表条目。"""

    name: str  # 模型标识，如 "xgboost_alpha"
    description: str  # 中文描述
    category: str  # 分类: ml / linear / ensemble / deep
    features: list[str]  # 依赖的因子名称列表
    storage_subdir: str = ""  # 存储子目录，留空则用 category/name
    filename_template: str = "{name}.pkl"
    backtest_report_path: str = ""  # 回测报告路径
    hyper_params: dict = field(default_factory=dict)

    def get_storage_path(self, base_dir: Path) -> Path:
        subdir = self.storage_subdir or f"{self.category}/{self.name}"
        path = base_dir / "model" / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path / self.filename_template.format(name=self.name)

    def get_backtest_report_path(self, base_dir: Path) -> Path:
        if self.backtest_report_path:
            return Path(self.backtest_report_path)
        return self.get_storage_path(base_dir).parent / "backtest_report.json"


class BaseModel(ABC):
    """模型基类，所有模型继承此类。"""

    def __init__(self, entry: ModelEntry):
        self.entry = entry
        self.name = entry.name

    @abstractmethod
    def train(self, X: DataFrame, y: Series, **kwargs) -> None:
        """训练模型。"""
        ...

    @abstractmethod
    def predict(self, X: DataFrame) -> Series:
        """使用模型进行预测。"""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
