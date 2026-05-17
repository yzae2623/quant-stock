"""autoresearch 数据准备脚本 — 一次性下载并缓存所有实验数据。

用法:
    cd D:/Coding/stock
    python autoresearch/prepare.py

将 HS300 成分股的数据缓存到 data/raw/autoresearch_cache/ 目录。
后续 evaluate.py 从缓存读取，不再调用 API。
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

# ---------------------------------------------------------------------------
# 固定常量
# ---------------------------------------------------------------------------

UNIVERSE = "000300.SH"
START_DATE = "20220101"
END_DATE = "20241231"
CACHE_DIR = Path(project_root) / "data" / "raw" / "autoresearch_cache"

# 需要缓存的逐股票 API（逐只股票拉取后合并）
PER_STOCK_APIS = ["daily", "daily_basic"]
# 需要缓存的逐股票财务 API
FINANCIAL_APIS = ["fina_indicator", "income", "cashflow", "balancesheet"]
# 全市场 API（一次性拉取）
ONCE_APIS = ["stock_basic"]


def fetch_constituents(fetcher: TushareFetcher) -> list[str]:
    """获取 HS300 成分股列表。"""
    logger.info(f"获取 {UNIVERSE} 成分股 @ {END_DATE}")
    df = fetcher.fetch_by_name("index_weight", index_code=UNIVERSE, trade_date=END_DATE)
    if df is None or df.empty:
        raise RuntimeError(f"未获取到成分股数据")
    codes = df["con_code"].tolist()
    logger.info(f"成分股数量: {len(codes)}")
    return codes


def fetch_per_stock(
    fetcher: TushareFetcher,
    ts_codes: list[str],
    api_name: str,
) -> pd.DataFrame:
    """逐只股票获取指定 API 数据，合并为一个 DataFrame。"""
    all_frames = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"  {api_name} 进度: {i+1}/{len(ts_codes)}")
            time.sleep(0.3)
        try:
            if api_name in ("daily",):
                df = fetcher.get_daily(code, START_DATE, END_DATE)
            elif api_name == "daily_basic":
                df = fetcher.fetch_by_name(
                    "daily_basic", ts_code=code, start_date=START_DATE, end_date=END_DATE
                )
            else:
                df = fetcher.fetch_by_name(api_name, ts_code=code)
            if df is not None and not df.empty:
                all_frames.append(df)
        except Exception as e:
            logger.warning(f"  {api_name} {code} 失败: {e}")
        time.sleep(0.15)

    if not all_frames:
        raise RuntimeError(f"未获取到任何 {api_name} 数据")
    result = pd.concat(all_frames, ignore_index=True)
    logger.info(f"  {api_name}: {len(result)} 行")
    return result


def fetch_financials(
    fetcher: TushareFetcher,
    ts_codes: list[str],
) -> dict[str, pd.DataFrame]:
    """获取财务类数据。"""
    result = {}
    for api_name in FINANCIAL_APIS:
        logger.info(f"获取 {api_name} ...")
        all_frames = []
        for i, code in enumerate(ts_codes):
            if (i + 1) % 50 == 0:
                logger.info(f"  {api_name} 进度: {i+1}/{len(ts_codes)}")
            try:
                df = fetcher.fetch_by_name(api_name, ts_code=code, period="")
                if df is not None and not df.empty:
                    all_frames.append(df)
            except Exception:
                pass
            time.sleep(0.15)
        if all_frames:
            result[api_name] = pd.concat(all_frames, ignore_index=True)
            logger.info(f"  {api_name}: {len(result[api_name])} 行")
        else:
            logger.warning(f"  {api_name}: 无数据")
    return result


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fetcher = TushareFetcher()

    # 1. 成分股
    ts_codes = fetch_constituents(fetcher)
    pd.DataFrame({"ts_code": ts_codes}).to_parquet(CACHE_DIR / "constituents.parquet")
    logger.info(f"成分股已保存")

    # 2. 逐股票日线 + daily_basic
    for api_name in PER_STOCK_APIS:
        out_path = CACHE_DIR / f"{api_name}.parquet"
        if out_path.exists():
            logger.info(f"{api_name}.parquet 已存在，跳过")
            continue
        logger.info(f"获取 {api_name} ...")
        df = fetch_per_stock(fetcher, ts_codes, api_name)
        df.to_parquet(out_path)
        logger.info(f"已保存 {out_path}")

    # 3. 财务数据
    fin_data = fetch_financials(fetcher, ts_codes)
    for api_name, df in fin_data.items():
        out_path = CACHE_DIR / f"{api_name}.parquet"
        if out_path.exists():
            logger.info(f"{api_name}.parquet 已存在，跳过")
            continue
        df.to_parquet(out_path)
        logger.info(f"已保存 {out_path}")

    # 4. 资金流数据
    mf_path = CACHE_DIR / "moneyflow.parquet"
    if not mf_path.exists():
        logger.info("获取 moneyflow ...")
        all_mf = []
        for i, code in enumerate(ts_codes):
            if (i + 1) % 50 == 0:
                logger.info(f"  moneyflow 进度: {i+1}/{len(ts_codes)}")
            try:
                df = fetcher.fetch_by_name(
                    "moneyflow", ts_code=code, start_date=START_DATE, end_date=END_DATE
                )
                if df is not None and not df.empty:
                    all_mf.append(df)
            except Exception:
                pass
            time.sleep(0.15)
        if all_mf:
            mf_df = pd.concat(all_mf, ignore_index=True)
            mf_df.to_parquet(mf_path)
            logger.info(f"已保存 {mf_path} ({len(mf_df)} 行)")

    # 5. stock_basic
    sb_path = CACHE_DIR / "stock_basic.parquet"
    if not sb_path.exists():
        logger.info("获取 stock_basic ...")
        sb = fetcher.fetch_by_name("stock_basic")
        if sb is not None and not sb.empty:
            sb.to_parquet(sb_path)
            logger.info(f"已保存 {sb_path}")

    # 6. 指数日线（基准）
    idx_path = CACHE_DIR / "index_daily.parquet"
    if not idx_path.exists():
        logger.info("获取 index_daily ...")
        idx = fetcher.fetch_by_name(
            "index_daily", ts_code=UNIVERSE, start_date=START_DATE, end_date=END_DATE
        )
        if idx is not None and not idx.empty:
            idx.to_parquet(idx_path)
            logger.info(f"已保存 {idx_path}")

    # 完整性检查
    logger.info("=" * 50)
    logger.info("数据缓存完整性检查:")
    required = ["constituents.parquet", "daily.parquet", "daily_basic.parquet"]
    for f in required:
        path = CACHE_DIR / f
        status = "OK" if path.exists() else "MISSING"
        logger.info(f"  {f}: {status}")

    optional = ["fina_indicator.parquet", "income.parquet", "cashflow.parquet",
                "balancesheet.parquet", "moneyflow.parquet", "stock_basic.parquet",
                "index_daily.parquet"]
    for f in optional:
        path = CACHE_DIR / f
        status = "OK" if path.exists() else "缺失 (部分因子不可用)"
        logger.info(f"  {f}: {status}")

    logger.info(f"\n缓存目录: {CACHE_DIR}")
    logger.info("Done! 可以开始自主实验。")


if __name__ == "__main__":
    main()
