"""Tushare 数据地图：字段定义、语义描述、存储路径映射。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "TushareField",
    "TushareApiDef",
    "register_api",
    "get_api",
    "get_registry",
    "list_api_names",
]


# ── 数据类 ─────────────────────────────────────────────────


@dataclass
class TushareField:
    """单个字段的元数据。"""

    name: str  # tushare 原始字段名
    dtype: str  # pandas dtype: "str", "float64", "int64"
    description: str  # 中文语义描述
    required: bool = False  # 是否为查询必需参数


@dataclass
class TushareApiDef:
    """一个 tushare 接口的完整定义。"""

    api_name: str  # 接口标识，如 "daily"
    description: str  # 中文描述
    pro_method: str  # pro 上的方法名，如 "daily"
    fields: list[TushareField]  # 字段列表
    category: str = "market"  # 分类: market, basic, finance, index, fund
    update_freq: str = "daily"  # 更新频率: daily, quarterly, static
    storage_subdir: str = ""  # 存储子目录，留空则用 api_name
    filename_template: str = "{api_name}.parquet"  # 文件名模板

    def get_storage_path(self, raw_dir: Path, **kwargs) -> Path:
        """根据模板生成本地存储路径。"""
        subdir = self.storage_subdir or self.api_name
        base = raw_dir / self.category / subdir
        base.mkdir(parents=True, exist_ok=True)
        filename = self.filename_template.format(api_name=self.api_name, **kwargs)
        return base / filename


# ── 注册表 ─────────────────────────────────────────────────

_REGISTRY: dict[str, TushareApiDef] = {}


def register_api(defn: TushareApiDef) -> TushareApiDef:
    """注册一个 API 定义到全局注册表。"""
    _REGISTRY[defn.api_name] = defn
    return defn


def get_api(api_name: str) -> TushareApiDef:
    """按名称获取 API 定义。"""
    if api_name not in _REGISTRY:
        raise KeyError(f"未注册的 API: {api_name}，已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[api_name]


def get_registry() -> dict[str, TushareApiDef]:
    """返回注册表的浅拷贝。"""
    return dict(_REGISTRY)


def list_api_names() -> list[str]:
    """返回所有已注册的 API 名称列表。"""
    return list(_REGISTRY.keys())


# ── market（行情）──────────────────────────────────────────

DAILY = register_api(
    TushareApiDef(
        api_name="daily",
        description="日线行情",
        pro_method="daily",
        category="market",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("open", "float64", "开盘价"),
            TushareField("high", "float64", "最高价"),
            TushareField("low", "float64", "最低价"),
            TushareField("close", "float64", "收盘价"),
            TushareField("pre_close", "float64", "昨收价"),
            TushareField("change", "float64", "涨跌额"),
            TushareField("pct_chg", "float64", "涨跌幅(%)"),
            TushareField("vol", "float64", "成交量(手)"),
            TushareField("amount", "float64", "成交额(千元)"),
        ],
    )
)

ADJ_FACTOR = register_api(
    TushareApiDef(
        api_name="adj_factor",
        description="复权因子",
        pro_method="adj_factor",
        category="market",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("adj_factor", "float64", "复权因子"),
        ],
    )
)

MONEYFLOW = register_api(
    TushareApiDef(
        api_name="moneyflow",
        description="个股资金流向",
        pro_method="moneyflow",
        category="market",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("buy_sm_vol", "float64", "小单买入量(手)"),
            TushareField("buy_sm_amount", "float64", "小单买入金额(万元)"),
            TushareField("sell_sm_vol", "float64", "小单卖出量(手)"),
            TushareField("sell_sm_amount", "float64", "小单卖出金额(万元)"),
            TushareField("buy_lg_vol", "float64", "大单买入量(手)"),
            TushareField("buy_lg_amount", "float64", "大单买入金额(万元)"),
            TushareField("sell_lg_vol", "float64", "大单卖出量(手)"),
            TushareField("sell_lg_amount", "float64", "大单卖出金额(万元)"),
            TushareField("net_mf_vol", "float64", "净流入量(手)"),
            TushareField("net_mf_amount", "float64", "净流入额(万元)"),
        ],
    )
)

STK_LIMIT = register_api(
    TushareApiDef(
        api_name="stk_limit",
        description="涨跌停价格",
        pro_method="stk_limit",
        category="market",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("up_limit", "float64", "涨停价"),
            TushareField("down_limit", "float64", "跌停价"),
        ],
    )
)

SUSPEND_D = register_api(
    TushareApiDef(
        api_name="suspend_d",
        description="停复牌信息",
        pro_method="suspend_d",
        category="market",
        update_freq="daily",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("suspend_date", "str", "停牌日期"),
            TushareField("resume_date", "str", "复牌日期"),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("suspend_reason", "str", "停牌原因"),
        ],
    )
)

# ── basic（基础）───────────────────────────────────────────

STOCK_BASIC = register_api(
    TushareApiDef(
        api_name="stock_basic",
        description="股票列表",
        pro_method="stock_basic",
        category="basic",
        update_freq="static",
        fields=[
            TushareField("ts_code", "str", "股票代码"),
            TushareField("symbol", "str", "股票代码(简)"),
            TushareField("name", "str", "股票名称"),
            TushareField("area", "str", "地域"),
            TushareField("industry", "str", "所属行业"),
            TushareField("market", "str", "市场类型"),
            TushareField("list_date", "str", "上市日期"),
        ],
    )
)

TRADE_CAL = register_api(
    TushareApiDef(
        api_name="trade_cal",
        description="交易日历",
        pro_method="trade_cal",
        category="basic",
        update_freq="static",
        fields=[
            TushareField("exchange", "str", "交易所", required=True),
            TushareField("cal_date", "str", "日历日期"),
            TushareField("is_open", "str", "是否交易日"),
            TushareField("pretrade_date", "str", "上一交易日"),
        ],
    )
)

CONCEPT = register_api(
    TushareApiDef(
        api_name="concept",
        description="概念股分类",
        pro_method="concept",
        category="basic",
        update_freq="static",
        fields=[
            TushareField("id", "str", "概念分类ID"),
            TushareField("code", "str", "概念代码"),
            TushareField("name", "str", "概念名称"),
        ],
    )
)

# ── finance（财务）─────────────────────────────────────────

INCOME = register_api(
    TushareApiDef(
        api_name="income",
        description="利润表",
        pro_method="income",
        category="finance",
        update_freq="quarterly",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("f_ann_date", "str", "实际公告日期"),
            TushareField("end_date", "str", "报告期"),
            TushareField("report_type", "str", "报告类型"),
            TushareField("total_revenue", "float64", "营业总收入"),
            TushareField("revenue", "float64", "营业收入"),
            TushareField("total_cogs", "float64", "营业总成本"),
            TushareField("oper_cost", "float64", "营业成本"),
            TushareField("sell_exp", "float64", "销售费用"),
            TushareField("admin_exp", "float64", "管理费用"),
            TushareField("operate_profit", "float64", "营业利润"),
            TushareField("total_profit", "float64", "利润总额"),
            TushareField("n_income", "float64", "净利润"),
            TushareField("n_income_attr_p", "float64", "归母净利润"),
            TushareField("eps", "float64", "基本每股收益"),
            TushareField("diluted_eps", "float64", "稀释每股收益"),
        ],
    )
)

BALANCESHEET = register_api(
    TushareApiDef(
        api_name="balancesheet",
        description="资产负债表",
        pro_method="balancesheet",
        category="finance",
        update_freq="quarterly",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("end_date", "str", "报告期"),
            TushareField("total_assets", "float64", "总资产"),
            TushareField("total_liab", "float64", "总负债"),
            TushareField("total_hldr_eqy_exc_min_int", "float64", "股东权益合计"),
            TushareField("total_share", "float64", "总股本"),
            TushareField("cap_rese", "float64", "资本公积金"),
            TushareField("surplus_rese", "float64", "盈余公积金"),
            TushareField("undistr_profit", "float64", "未分配利润"),
        ],
    )
)

CASHFLOW = register_api(
    TushareApiDef(
        api_name="cashflow",
        description="现金流量表",
        pro_method="cashflow",
        category="finance",
        update_freq="quarterly",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("end_date", "str", "报告期"),
            TushareField("c_fr_sale_sg", "float64", "销售商品收到的现金"),
            TushareField("c_paid_goods_s", "float64", "购买商品支付的现金"),
            TushareField("n_cashflow_act", "float64", "经营活动净现金流"),
            TushareField("n_cashflow_inv_act", "float64", "投资活动净现金流"),
            TushareField("n_cashflow_fnc_act", "float64", "筹资活动净现金流"),
            TushareField("c_cash_equ_end_period", "float64", "期末现金等价物"),
        ],
    )
)

FORECAST = register_api(
    TushareApiDef(
        api_name="forecast",
        description="业绩预告",
        pro_method="forecast",
        category="finance",
        update_freq="quarterly",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("end_date", "str", "报告期"),
            TushareField("type", "str", "预告类型"),
            TushareField("p_change_min", "float64", "预告净利润变动下限(%)"),
            TushareField("p_change_max", "float64", "预告净利润变动上限(%)"),
            TushareField("net_profit_min", "float64", "预告净利润下限(万元)"),
            TushareField("net_profit_max", "float64", "预告净利润上限(万元)"),
        ],
    )
)

DIVIDEND = register_api(
    TushareApiDef(
        api_name="dividend",
        description="分红送转",
        pro_method="dividend",
        category="finance",
        update_freq="quarterly",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("end_date", "str", "分红年度"),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("div_proc", "str", "实施进度"),
            TushareField("stk_div", "float64", "每股送转股(股)"),
            TushareField("stk_bo_rate", "float64", "每股转增股(股)"),
            TushareField("cash_div", "float64", "每股分红(税前)"),
            TushareField("cash_div_tax", "float64", "每股分红(税后)"),
            TushareField("record_date", "str", "股权登记日"),
            TushareField("ex_date", "str", "除权除息日"),
            TushareField("pay_date", "str", "派息日"),
        ],
    )
)

# ── index（指数）───────────────────────────────────────────

INDEX_DAILY = register_api(
    TushareApiDef(
        api_name="index_daily",
        description="指数日线行情",
        pro_method="index_daily",
        category="index",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "指数代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("close", "float64", "收盘价"),
            TushareField("open", "float64", "开盘价"),
            TushareField("high", "float64", "最高价"),
            TushareField("low", "float64", "最低价"),
            TushareField("pre_close", "float64", "昨收价"),
            TushareField("change", "float64", "涨跌额"),
            TushareField("pct_chg", "float64", "涨跌幅(%)"),
            TushareField("vol", "float64", "成交量(手)"),
            TushareField("amount", "float64", "成交额(千元)"),
        ],
    )
)

INDEX_WEIGHT = register_api(
    TushareApiDef(
        api_name="index_weight",
        description="指数成分和权重",
        pro_method="index_weight",
        category="index",
        update_freq="daily",
        fields=[
            TushareField("index_code", "str", "指数代码", required=True),
            TushareField("con_code", "str", "成分股代码"),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("weight", "float64", "权重(%)"),
        ],
    )
)

# ── fund（基金）────────────────────────────────────────────

FUND_NAV = register_api(
    TushareApiDef(
        api_name="fund_nav",
        description="基金净值",
        pro_method="fund_nav",
        category="fund",
        update_freq="daily",
        fields=[
            TushareField("ts_code", "str", "基金代码", required=True),
            TushareField("end_date", "str", "净值日期"),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("unit_nav", "float64", "单位净值"),
            TushareField("accum_nav", "float64", "累计净值"),
            TushareField("accum_nav_unit", "float64", "单位累计净值"),
        ],
    )
)

# ── market（扩展）────────────────────────────────────────

DAILY_BASIC = register_api(
    TushareApiDef(
        api_name="daily_basic",
        description="每日指标",
        pro_method="daily_basic",
        category="market",
        update_freq="daily",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("trade_date", "str", "交易日期"),
            TushareField("close", "float64", "收盘价"),
            TushareField("turnover_rate", "float64", "换手率(%)"),
            TushareField("turnover_rate_f", "float64", "流通换手率(%)"),
            TushareField("volume_ratio", "float64", "量比"),
            TushareField("pe", "float64", "市盈率(动态)"),
            TushareField("pe_ttm", "float64", "市盈率(TTM)"),
            TushareField("pb", "float64", "市净率"),
            TushareField("ps", "float64", "市销率(动态)"),
            TushareField("ps_ttm", "float64", "市销率(TTM)"),
            TushareField("dv_ratio", "float64", "股息率(%)"),
            TushareField("dv_ttm", "float64", "股息率TTM(%)"),
            TushareField("total_mv", "float64", "总市值(万元)"),
            TushareField("circ_mv", "float64", "流通市值(万元)"),
        ],
    )
)

# ── finance（扩展）────────────────────────────────────────

FINA_INDICATOR = register_api(
    TushareApiDef(
        api_name="fina_indicator",
        description="财务指标",
        pro_method="fina_indicator",
        category="finance",
        update_freq="quarterly",
        filename_template="{ts_code}.parquet",
        fields=[
            TushareField("ts_code", "str", "股票代码", required=True),
            TushareField("ann_date", "str", "公告日期"),
            TushareField("end_date", "str", "报告期"),
            TushareField("roe", "float64", "净资产收益率(摊薄)"),
            TushareField("roe_waa", "float64", "加权平均净资产收益率"),
            TushareField("roa", "float64", "总资产报酬率"),
            TushareField("grossprofit_margin", "float64", "毛利率(%)"),
            TushareField("netprofit_margin", "float64", "净利率(%)"),
            TushareField("q_roe", "float64", "单季度净资产收益率"),
            TushareField("q_netprofit_margin", "float64", "单季度净利率(%)"),
            TushareField("or_yoy", "float64", "营业收入同比增长率(%)"),
            TushareField("profit_yoy", "float64", "净利润同比增长率(%)"),
        ],
    )
)
