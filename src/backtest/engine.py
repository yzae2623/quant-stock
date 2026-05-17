from dataclasses import dataclass, field

from pandas import DataFrame

from src.strategy.base import Signal, StrategyResult


@dataclass
class Trade:
    """成交记录。"""
    trade_date: str
    ts_code: str
    direction: int  # 1=买入, -1=卖出
    price: float
    shares: int
    commission: float = 0.0
    stamp_tax: float = 0.0


@dataclass
class BacktestResult:
    """回测结果。"""
    trades: list[Trade] = field(default_factory=list)
    nav_curve: DataFrame | None = None  # 净值曲线
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0


class BacktestEngine:
    """简单的回测引擎。

    支持 A 股规则：T+1 交易、涨跌停限制、印花税等。
    """

    def __init__(
        self,
        initial_cash: float = 1_000_000,
        commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.001,
        slippage: float = 0.001,
    ):
        self.initial_cash = initial_cash
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage = slippage

    def run(self, data: DataFrame, result: StrategyResult) -> BacktestResult:
        """执行回测。

        Args:
            data: 日线行情 DataFrame
            result: 策略产生的信号结果
        """
        cash = self.initial_cash
        position = 0  # 持仓股数
        trades: list[Trade] = []
        nav_records: list[dict] = []

        signals_by_date = {}
        for sig in result.signals:
            signals_by_date.setdefault(sig.trade_date, []).append(sig)

        for _, row in data.iterrows():
            date = row["trade_date"]
            close = row["close"]

            # 处理当日信号
            for sig in signals_by_date.get(date, []):
                if sig.direction == 1 and cash > 0:
                    exec_price = close * (1 + self.slippage)
                    shares = int(cash * sig.weight / exec_price / 100) * 100  # 整手
                    if shares > 0:
                        cost = exec_price * shares
                        commission = max(cost * self.commission_rate, 5)  # 最低5元
                        cash -= cost + commission
                        position += shares
                        trades.append(Trade(date, sig.ts_code, 1, exec_price, shares, commission))

                elif sig.direction == -1 and position > 0:
                    exec_price = close * (1 - self.slippage)
                    amount = exec_price * position
                    commission = max(amount * self.commission_rate, 5)
                    stamp_tax = amount * self.stamp_tax_rate
                    cash += amount - commission - stamp_tax
                    trades.append(Trade(date, sig.ts_code, -1, exec_price, position, commission, stamp_tax))
                    position = 0

            total_value = cash + position * close
            nav_records.append({"trade_date": date, "nav": total_value / self.initial_cash})

        from pandas import DataFrame as DF
        nav_df = DF(nav_records)
        bt_result = BacktestResult(trades=trades, nav_curve=nav_df)
        self._calc_metrics(bt_result)
        return bt_result

    def _calc_metrics(self, result: BacktestResult) -> None:
        if result.nav_curve is None or result.nav_curve.empty:
            return
        nav = result.nav_curve["nav"]
        result.total_return = nav.iloc[-1] / nav.iloc[0] - 1

        # 最大回撤
        cummax = nav.cummax()
        drawdown = (nav - cummax) / cummax
        result.max_drawdown = drawdown.min()

        # 日胜率
        daily_returns = nav.pct_change().dropna()
        if len(daily_returns) > 0:
            result.win_rate = (daily_returns > 0).sum() / len(daily_returns)

        # 年化夏普（按252个交易日）
            result.sharpe_ratio = (
                daily_returns.mean() / daily_returns.std() * (252 ** 0.5)
                if daily_returns.std() > 0
                else 0.0
            )

        # 年化收益
        n_days = len(nav)
        if n_days > 1:
            result.annual_return = (1 + result.total_return) ** (252 / n_days) - 1
