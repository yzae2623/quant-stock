"""预注册因子定义。"""

from src.factor.base import FactorEntry
from src.factor.registry import register_factor

# ── value（价值）──────────────────────────────────────────

PE_RATIO = register_factor(
    FactorEntry(
        name="pe_ttm",
        description="市盈率（TTM）",
        category="value",
        formula="daily_basic.pe_ttm",
        data_dependencies=["daily_basic"],
    )
)

PB_RATIO = register_factor(
    FactorEntry(
        name="pb",
        description="市净率",
        category="value",
        formula="daily_basic.pb",
        data_dependencies=["daily_basic"],
    )
)

PS_RATIO = register_factor(
    FactorEntry(
        name="ps_ttm",
        description="市销率（TTM）",
        category="value",
        formula="daily_basic.ps_ttm",
        data_dependencies=["daily_basic"],
    )
)

DV_TTM = register_factor(
    FactorEntry(
        name="dv_ttm",
        description="股息率（TTM）",
        category="value",
        formula="daily_basic.dv_ttm",
        data_dependencies=["daily_basic"],
    )
)

# ── momentum（动量）───────────────────────────────────────

MOMENTUM_1M = register_factor(
    FactorEntry(
        name="momentum_1m",
        description="1月动量（20日涨幅）",
        category="momentum",
        formula="close.pct_change(20)",
        data_dependencies=["daily"],
    )
)

MOMENTUM_3M = register_factor(
    FactorEntry(
        name="momentum_3m",
        description="3月动量（60日涨幅）",
        category="momentum",
        formula="close.pct_change(60)",
        data_dependencies=["daily"],
    )
)

REVERSAL_5D = register_factor(
    FactorEntry(
        name="reversal_5d",
        description="5日反转",
        category="momentum",
        formula="-close.pct_change(5)",
        data_dependencies=["daily"],
    )
)

# ── volatility（波动率）───────────────────────────────────

VOLATILITY_20D = register_factor(
    FactorEntry(
        name="volatility_20d",
        description="20日波动率",
        category="volatility",
        formula="daily_ret.rolling(20).std() * sqrt(252)",
        data_dependencies=["daily"],
    )
)

VOLATILITY_60D = register_factor(
    FactorEntry(
        name="volatility_60d",
        description="60日波动率",
        category="volatility",
        formula="daily_ret.rolling(60).std() * sqrt(252)",
        data_dependencies=["daily"],
    )
)

# ── quality（质量）────────────────────────────────────────

ROE = register_factor(
    FactorEntry(
        name="roe",
        description="净资产收益率(ROE)",
        category="quality",
        formula="fina_indicator.roe_waa",
        data_dependencies=["fina_indicator"],
    )
)

GROSS_MARGIN = register_factor(
    FactorEntry(
        name="gross_margin",
        description="毛利率",
        category="quality",
        formula="fina_indicator.grossprofit_margin",
        data_dependencies=["fina_indicator"],
    )
)

NET_MARGIN = register_factor(
    FactorEntry(
        name="net_margin",
        description="净利率",
        category="quality",
        formula="fina_indicator.netprofit_margin",
        data_dependencies=["fina_indicator"],
    )
)

ACCRUALS = register_factor(
    FactorEntry(
        name="accruals",
        description="应计利润（盈利质量）",
        category="quality",
        formula="(n_income - n_cashflow_act) / total_assets",
        data_dependencies=["income", "cashflow", "balancesheet"],
    )
)

# ── technical（技术）──────────────────────────────────────

TURNOVER_RATE = register_factor(
    FactorEntry(
        name="turnover_rate",
        description="换手率",
        category="technical",
        formula="daily_basic.turnover_rate",
        data_dependencies=["daily_basic"],
    )
)

AMIHUD = register_factor(
    FactorEntry(
        name="amihud",
        description="Amihud非流动性",
        category="technical",
        formula="mean(|daily_ret| / amount, 20)",
        data_dependencies=["daily"],
    )
)

# ── size（规模）───────────────────────────────────────────

LN_MARKET_CAP = register_factor(
    FactorEntry(
        name="ln_market_cap",
        description="对数市值",
        category="size",
        formula="log(daily_basic.total_mv)",
        data_dependencies=["daily_basic"],
    )
)

# ── growth（成长）─────────────────────────────────────────

REVENUE_GROWTH_YOY = register_factor(
    FactorEntry(
        name="revenue_growth_yoy",
        description="营收同比增速",
        category="growth",
        formula="fina_indicator.or_yoy",
        data_dependencies=["fina_indicator"],
    )
)

PROFIT_GROWTH_YOY = register_factor(
    FactorEntry(
        name="profit_growth_yoy",
        description="净利润同比增速",
        category="growth",
        formula="fina_indicator.profit_yoy",
        data_dependencies=["fina_indicator"],
    )
)

ROE_CHANGE = register_factor(
    FactorEntry(
        name="roe_change",
        description="ROE同比变化",
        category="growth",
        formula="roe_waa - roe_waa(lag1)",
        data_dependencies=["fina_indicator"],
    )
)

# ── technical（扩展）──────────────────────────────────────

RSI_14D = register_factor(
    FactorEntry(
        name="rsi_14d",
        description="14日相对强弱指标",
        category="technical",
        formula="RSI(close, 14)",
        data_dependencies=["daily"],
    )
)

MACD_HIST = register_factor(
    FactorEntry(
        name="macd_hist",
        description="MACD柱状图",
        category="technical",
        formula="MACD(12,26,9) histogram",
        data_dependencies=["daily"],
    )
)

BOLLINGER_PCT = register_factor(
    FactorEntry(
        name="bollinger_pct",
        description="布林带%b",
        category="technical",
        formula="(close - lower) / (upper - lower), 20日",
        data_dependencies=["daily"],
    )
)

# ── capital_flow（资金流）─────────────────────────────────

NET_MF_AMOUNT_20D = register_factor(
    FactorEntry(
        name="net_mf_amount_20d",
        description="20日净流入均值",
        category="capital_flow",
        formula="moneyflow.net_mf_amount.rolling(20).mean()",
        data_dependencies=["moneyflow"],
    )
)

LARGE_ORDER_RATIO = register_factor(
    FactorEntry(
        name="large_order_ratio",
        description="大单成交占比",
        category="capital_flow",
        formula="(buy_lg_amount + sell_lg_amount) / (buy_sm_amount + sell_sm_amount + buy_lg_amount + sell_lg_amount)",
        data_dependencies=["moneyflow"],
    )
)

# ── liquidity（流动性）───────────────────────────────────

AVG_AMOUNT_20D = register_factor(
    FactorEntry(
        name="avg_amount_20d",
        description="20日平均成交额",
        category="liquidity",
        formula="daily.amount.rolling(20).mean()",
        data_dependencies=["daily"],
    )
)

VOLUME_RATIO_5D = register_factor(
    FactorEntry(
        name="volume_ratio_5d",
        description="5日量比（当日成交量 / 5日均量）",
        category="liquidity",
        formula="vol / vol.rolling(5).mean()",
        data_dependencies=["daily"],
    )
)
