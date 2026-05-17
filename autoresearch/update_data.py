"""下载 2025-2026 补充数据，与现有 2022-2024 缓存合并。

用法:
    python autoresearch/update_data.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from loguru import logger

from src.data.fetcher import TushareFetcher

CACHE_DIR = Path(project_root) / "data" / "raw" / "autoresearch_cache"
UNIVERSE = "000300.SH"
NEW_START = "20250101"
NEW_END = "20260517"


def load_constituents() -> list[str]:
    path = CACHE_DIR / "constituents.parquet"
    df = pd.read_parquet(path)
    return df["ts_code"].tolist()


def append_per_stock(fetcher: TushareFetcher, ts_codes: list[str], api_name: str):
    existing_path = CACHE_DIR / f"{api_name}.parquet"
    existing = pd.read_parquet(existing_path)
    logger.info(f"{api_name} 现有: {len(existing)} 行, 日期范围 {existing['trade_date'].min()}-{existing['trade_date'].max()}")

    all_frames = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"  {api_name} 进度: {i+1}/{len(ts_codes)}")
            time.sleep(0.3)
        try:
            if api_name == "daily":
                df = fetcher.get_daily(code, NEW_START, NEW_END)
            elif api_name == "daily_basic":
                df = fetcher.fetch_by_name(
                    "daily_basic", ts_code=code, start_date=NEW_START, end_date=NEW_END
                )
            elif api_name == "moneyflow":
                df = fetcher.fetch_by_name(
                    "moneyflow", ts_code=code, start_date=NEW_START, end_date=NEW_END
                )
            else:
                continue
            if df is not None and not df.empty:
                all_frames.append(df)
        except Exception as e:
            logger.warning(f"  {api_name} {code} 失败: {e}")
        time.sleep(0.15)

    if not all_frames:
        logger.warning(f"{api_name}: 无新数据")
        return

    new_data = pd.concat(all_frames, ignore_index=True)
    logger.info(f"{api_name} 新获取: {len(new_data)} 行")

    combined = pd.concat([existing, new_data], ignore_index=True)
    combined = combined.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
    combined = combined.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    combined.to_parquet(existing_path)
    logger.info(f"{api_name} 合并后: {len(combined)} 行, 日期范围 {combined['trade_date'].min()}-{combined['trade_date'].max()}")


def append_index_daily(fetcher: TushareFetcher):
    existing_path = CACHE_DIR / "index_daily.parquet"
    existing = pd.read_parquet(existing_path)
    logger.info(f"index_daily 现有: {len(existing)} 行")

    new_data = fetcher.fetch_by_name(
        "index_daily", ts_code=UNIVERSE, start_date=NEW_START, end_date=NEW_END
    )
    if new_data is None or new_data.empty:
        logger.warning("index_daily: 无新数据")
        return

    logger.info(f"index_daily 新获取: {len(new_data)} 行")
    combined = pd.concat([existing, new_data], ignore_index=True)
    combined = combined.drop_duplicates(subset=["trade_date"], keep="last")
    combined = combined.sort_values("trade_date").reset_index(drop=True)
    combined.to_parquet(existing_path)
    logger.info(f"index_daily 合并后: {len(combined)} 行, 日期范围 {combined['trade_date'].min()}-{combined['trade_date'].max()}")


def main():
    fetcher = TushareFetcher()
    ts_codes = load_constituents()
    logger.info(f"成分股数量: {len(ts_codes)}")

    for api_name in ["daily", "daily_basic", "moneyflow"]:
        logger.info(f"{'='*50}")
        logger.info(f"下载 {api_name} ({NEW_START}~{NEW_END})...")
        append_per_stock(fetcher, ts_codes, api_name)

    logger.info(f"{'='*50}")
    logger.info("下载 index_daily...")
    append_index_daily(fetcher)

    logger.info("Done!")


if __name__ == "__main__":
    main()
