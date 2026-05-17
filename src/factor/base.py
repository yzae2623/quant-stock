"""因子层：注册表条目 dataclass + 抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from pandas import DataFrame


@dataclass
class FactorEntry:
    """因子注册表条目。"""

    name: str  # 因子标识，如 "pe_ratio"
    description: str  # 中文语义描述
    category: str  # 分类: value / momentum / volatility / quality / technical
    formula: str  # 公式或计算逻辑文本描述
    data_dependencies: list[str]  # 依赖的 tushare API 名称
    storage_subdir: str = ""  # 存储子目录，留空则用 category/name
    filename_template: str = "{name}.parquet"
    backtest_report_path: str = ""  # 回测报告路径，留空则用默认

    def get_storage_path(self, base_dir: Path) -> Path:
        subdir = self.storage_subdir or f"{self.category}/{self.name}"
        path = base_dir / "factor" / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path / self.filename_template.format(name=self.name)

    def get_backtest_report_path(self, base_dir: Path) -> Path:
        if self.backtest_report_path:
            return Path(self.backtest_report_path)
        return self.get_storage_path(base_dir).parent / "backtest_report.json"


class BaseFactor(ABC):
    """因子基类，所有因子计算器继承此类。"""

    def __init__(self, entry: FactorEntry):
        self.entry = entry
        self.name = entry.name

    @abstractmethod
    def calculate(self, data: dict[str, DataFrame]) -> DataFrame:
        """计算因子值。

        Args:
            data: 键为 API 名称，值为对应 DataFrame。
                  如 {"daily": df_daily, "income": df_income}

        Returns:
            DataFrame 至少包含 ts_code, trade_date, factor_value 列
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
