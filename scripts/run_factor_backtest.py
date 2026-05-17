"""沪深300因子回测运行脚本。

用法:
    python scripts/run_factor_backtest.py
    python scripts/run_factor_backtest.py --start 20220101 --end 20241231
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import time

import numpy as np
import pandas as pd
from loguru import logger

from src.data.data_map import get_api
from src.data.fetcher import TushareFetcher
from src.factor.backtest import (
    FactorReport,
    calc_factor_ic,
    calc_factor_report,
    generate_report,
    prepare_factor_data,
    quantile_backtest,
    save_report_json,
)
from src.factor.factors import FACTOR_IMPLEMENTATIONS, get_factor_class
from src.factor.registry import get_factor

# 沪深300指数代码
HS300_CODE = "000300.SH"


def fetch_hs300_constituents(fetcher: TushareFetcher, trade_date: str) -> pd.DataFrame:
    """获取沪深300最新成分股列表。"""
    logger.info(f"获取沪深300成分股: {HS300_CODE} @ {trade_date}")
    df = fetcher.fetch_by_name("index_weight", index_code=HS300_CODE, trade_date=trade_date)
    if df is None or df.empty:
        raise RuntimeError(f"未获取到沪深300成分股数据，trade_date={trade_date}")
    logger.info(f"沪深300成分股数量: {len(df)}")
    return df


def fetch_batch_daily(
    fetcher: TushareFetcher,
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """批量获取多只股票日线行情。"""
    all_frames = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"获取日线进度: {i+1}/{len(ts_codes)}")
            time.sleep(0.3)
        try:
            df = fetcher.get_daily(code, start_date, end_date)
            if df is not None and not df.empty:
                all_frames.append(df)
        except Exception as e:
            logger.warning(f"获取 {code} 日线失败: {e}")
            continue
        time.sleep(0.15)
    if not all_frames:
        raise RuntimeError("未获取到任何日线数据")
    result = pd.concat(all_frames, ignore_index=True)
    logger.info(f"日线数据总量: {len(result)} 行")
    return result


def fetch_batch_daily_basic(
    fetcher: TushareFetcher,
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """批量获取每日指标（PE/PB/市值等）。"""
    all_frames = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"获取每日指标进度: {i+1}/{len(ts_codes)}")
            time.sleep(0.3)
        try:
            df = fetcher.fetch_by_name(
                "daily_basic", ts_code=code, start_date=start_date, end_date=end_date
            )
            if df is not None and not df.empty:
                all_frames.append(df)
        except Exception as e:
            logger.warning(f"获取 {code} daily_basic 失败: {e}")
            continue
        time.sleep(0.15)
    if not all_frames:
        raise RuntimeError("未获取到任何 daily_basic 数据")
    result = pd.concat(all_frames, ignore_index=True)
    logger.info(f"daily_basic 数据总量: {len(result)} 行")
    return result


def fetch_financial_data(
    fetcher: TushareFetcher,
    ts_codes: list[str],
) -> dict[str, pd.DataFrame]:
    """获取财务相关数据（fina_indicator, income, cashflow, balancesheet）。"""
    result = {}

    # fina_indicator
    logger.info("获取 fina_indicator ...")
    all_fi = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"fina_indicator 进度: {i+1}/{len(ts_codes)}")
        try:
            df = fetcher.fetch_by_name("fina_indicator", ts_code=code)
            if df is not None and not df.empty:
                all_fi.append(df)
        except Exception:
            pass
        time.sleep(0.15)
    if all_fi:
        result["fina_indicator"] = pd.concat(all_fi, ignore_index=True)
        logger.info(f"fina_indicator: {len(result['fina_indicator'])} 行")

    # income
    logger.info("获取 income ...")
    all_inc = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"income 进度: {i+1}/{len(ts_codes)}")
        try:
            df = fetcher.fetch_by_name("income", ts_code=code, period="")
            if df is not None and not df.empty:
                all_inc.append(df)
        except Exception:
            pass
        time.sleep(0.15)
    if all_inc:
        result["income"] = pd.concat(all_inc, ignore_index=True)

    # cashflow
    logger.info("获取 cashflow ...")
    all_cf = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"cashflow 进度: {i+1}/{len(ts_codes)}")
        try:
            df = fetcher.fetch_by_name("cashflow", ts_code=code, period="")
            if df is not None and not df.empty:
                all_cf.append(df)
        except Exception:
            pass
        time.sleep(0.15)
    if all_cf:
        result["cashflow"] = pd.concat(all_cf, ignore_index=True)

    # balancesheet
    logger.info("获取 balancesheet ...")
    all_bs = []
    for i, code in enumerate(ts_codes):
        if (i + 1) % 50 == 0:
            logger.info(f"balancesheet 进度: {i+1}/{len(ts_codes)}")
        try:
            df = fetcher.fetch_by_name("balancesheet", ts_code=code, period="")
            if df is not None and not df.empty:
                all_bs.append(df)
        except Exception:
            pass
        time.sleep(0.15)
    if all_bs:
        result["balancesheet"] = pd.concat(all_bs, ignore_index=True)

    return result


def run_factor_backtest(
    start_date: str = "20220101",
    end_date: str = "20241231",
    forward_days: int = 20,
    output_dir: str = "data/factor/reports",
) -> None:
    """运行全部因子回测。"""
    fetcher = TushareFetcher()

    # 1. 获取沪深300成分股（用最近一个交易日）
    logger.info("=" * 60)
    logger.info("Step 1: 获取沪深300成分股")
    constituents = fetch_hs300_constituents(fetcher, end_date)
    ts_codes = constituents["con_code"].tolist()

    # 2. 获取日线数据
    logger.info("=" * 60)
    logger.info("Step 2: 获取成分股日线数据")
    daily_df = fetch_batch_daily(fetcher, ts_codes, start_date, end_date)

    # 3. 获取 daily_basic
    logger.info("=" * 60)
    logger.info("Step 3: 获取每日指标数据")
    daily_basic_df = fetch_batch_daily_basic(fetcher, ts_codes, start_date, end_date)

    # 4. 获取财务数据
    logger.info("=" * 60)
    logger.info("Step 4: 获取财务数据")
    financial_data = fetch_financial_data(fetcher, ts_codes)

    # 5. 逐因子计算 + 回测
    logger.info("=" * 60)
    logger.info("Step 5: 逐因子计算与回测")
    output_path = Path(output_dir)
    all_reports: list[FactorReport] = []

    for factor_name, factor_cls in FACTOR_IMPLEMENTATIONS.items():
        logger.info(f"\n>>> 因子: {factor_name}")

        # 准备该因子需要的数据
        entry = get_factor(factor_name)
        deps = entry.data_dependencies
        factor_data: dict[str, pd.DataFrame] = {}

        missing = False
        for dep in deps:
            if dep == "daily":
                factor_data["daily"] = daily_df
            elif dep == "daily_basic":
                factor_data["daily_basic"] = daily_basic_df
            elif dep in financial_data:
                factor_data[dep] = financial_data[dep]
            else:
                logger.warning(f"  跳过 {factor_name}: 缺少数据源 {dep}")
                missing = True
                break

        if missing:
            continue

        # 计算因子值
        try:
            calculator = factor_cls(entry)
            factor_df = calculator.calculate(factor_data)
        except Exception as e:
            logger.warning(f"  因子计算失败 {factor_name}: {e}")
            continue

        if factor_df is None or factor_df.empty:
            logger.warning(f"  因子值为空: {factor_name}")
            continue

        # 准备回测数据：合并因子值 + 下期收益
        merged = prepare_factor_data(factor_df, daily_df, forward_days=forward_days)
        if merged.empty or len(merged) < 500:
            logger.warning(f"  回测数据不足: {factor_name} ({len(merged)} 行)")
            continue

        # 计算 IC 序列
        ic_df = calc_factor_ic(merged)
        if ic_df.empty:
            logger.warning(f"  IC 序列为空: {factor_name}")
            continue

        # IC 报告
        report = calc_factor_report(ic_df, factor_name=factor_name)

        # 分层回测
        _, quantile_stats = quantile_backtest(merged, n_quantiles=5)

        # 输出报告
        text = generate_report(report, quantile_stats)
        print(text)

        # 保存 JSON
        save_report_json(report, quantile_stats, output_path / f"{factor_name}.json")

        all_reports.append(report)

    # 6. 汇总
    if all_reports:
        print("\n" + "=" * 60)
        print("因子回测汇总")
        print("=" * 60)
        print(f"{'因子':>18s} | {'IC均值':>8s} | {'IR':>6s} | {'IC胜率':>7s} | {'t值':>7s}")
        print("-" * 60)
        for r in sorted(all_reports, key=lambda x: abs(x.ic_mean), reverse=True):
            print(
                f"{r.factor_name:>18s} | {r.ic_mean:>8.4f} | {r.ir:>6.2f} | "
                f"{r.ic_win_rate:>6.2%} | {r.t_stat:>7.2f}"
            )
        print("=" * 60)
    else:
        logger.warning("无有效的因子回测结果")


def main():
    parser = argparse.ArgumentParser(description="沪深300因子回测")
    parser.add_argument("--start", default="20220101", help="开始日期 (YYYYMMDD)")
    parser.add_argument("--end", default="20241231", help="结束日期 (YYYYMMDD)")
    parser.add_argument("--forward", type=int, default=20, help="前瞻天数（默认20）")
    parser.add_argument("--output", default="data/factor/reports", help="报告输出目录")
    args = parser.parse_args()

    run_factor_backtest(
        start_date=args.start,
        end_date=args.end,
        forward_days=args.forward,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
