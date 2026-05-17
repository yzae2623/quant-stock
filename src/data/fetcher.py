import os
from pathlib import Path

import tushare as ts
import yaml
from loguru import logger
from pandas import DataFrame


def load_config(config_path: str = "config/config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        path = Path("config/config.example.yaml")
        logger.warning(f"config.yaml not found, using {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TushareFetcher:
    """A股数据获取器，基于 Tushare Pro API。"""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        token = os.environ.get("TUSHARE_TOKEN") or self.config.get("tushare", {}).get("token", "")
        if not token or token == "your_tushare_token_here":
            raise ValueError("请设置 TUSHARE_TOKEN 环境变量或在 config.yaml 中填入 token")
        ts.set_token(token)
        self.pro = ts.pro_api()
        logger.info("Tushare API 已初始化")

    def get_daily(self, ts_code: str, start_date: str, end_date: str) -> DataFrame:
        """获取日线行情。

        Args:
            ts_code: 股票代码，如 "000001.SZ"
            start_date: 开始日期，如 "20200101"
            end_date: 结束日期，如 "20241231"
        """
        logger.info(f"获取日线: {ts_code} [{start_date} ~ {end_date}]")
        df = self.pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        df = df.sort_values("trade_date").reset_index(drop=True)
        return df

    def get_stock_basic(self, status: str = "L") -> DataFrame:
        """获取股票列表。

        Args:
            status: 上市状态，L=上市 D=退市 P=暂停上市
        """
        return self.pro.stock_basic(exchange="", list_status=status)

    def get_trade_cal(self, start_date: str, end_date: str) -> DataFrame:
        """获取交易日历。"""
        return self.pro.trade_cal(exchange="SSE", start_date=start_date, end_date=end_date)

    def get_index_daily(self, ts_code: str, start_date: str, end_date: str) -> DataFrame:
        """获取指数日线行情。"""
        df = self.pro.index_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        return df.sort_values("trade_date").reset_index(drop=True)

    def get_financial(self, ts_code: str, period: str) -> DataFrame:
        """获取财务数据（利润表）。"""
        return self.pro.income(ts_code=ts_code, period=period)
