"""小型独立行情/账户替身；真实core验证另由集成测试承担。"""
from datetime import date, timedelta
from types import SimpleNamespace

from backtest_core.contracts.market import MarketBar

from backtest.cnn_adapter.common import signal_time_for
from backtest.cnn_adapter.dynamic_inputs import DynamicInputs

DAYS = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(100)
             if (date(2020, 1, 1) + timedelta(days=i)).weekday() < 5)[:60]
CODE = '000001.SZ'


def bar(day, code=CODE, price=10.0, *, open_price=None) -> MarketBar:
    return MarketBar(code, day, open_price if open_price is not None else price,
                     price + 1, price - 1, price, 100_000_000, price * 100_000_000,
                     True, False, False)


class TinyMarket:
    def __init__(self, prices=None):
        self.prices = prices or {}
        self.missing = set()
        self.calls = []

    def get_bar(self, instrument_id, trading_date) -> MarketBar | None:
        if (instrument_id, trading_date) in self.missing:
            return None
        price = self.prices.get((instrument_id, trading_date), 10.0)
        return bar(trading_date, instrument_id, price)

    def get_history(self, instrument_id, end_date, lookback_days):
        return tuple(value for day in tuple(d for d in DAYS if d <= end_date)[-lookback_days:]
                     if (value := self.get_bar(instrument_id, day)) is not None)

    def get_bars(self, instrument_ids, start, end, interval='1d'):
        self.calls.append((tuple(instrument_ids), start, end))
        return {code: tuple(value for day in DAYS if start <= day <= end
                            if (value := self.get_bar(code, day)) is not None) for code in instrument_ids}


class TinyAdapter:
    true_ret: dict[date, float]

    def __init__(self, daily=None):
        self.daily = daily or {}
        self.queries = []

    def predictions_for_date(self, day):
        self.queries.append(day)
        return tuple(SimpleNamespace(instrument_id=code, value=value, signal_time=signal_time_for(day),
                                     ranking_direction=SimpleNamespace(value='descending'))
                     for code, value in self.daily.get(day, {CODE: 1.0}).items())

    def actuals_for_cross_section(self, day):
        raise AssertionError('labels are forbidden in decisions')


def inputs(ca=()):
    return DynamicInputs(DAYS, ca_lookup=lambda day: ((code, when) for code, when in ca if when <= day),
                         fee_estimator=lambda day, code, shares, price: 5.0,
                         fee_identity={'fixture': 'five_per_buy'}, source_identity={'fixture': 'tiny_raw'})


def account(quantity=0, *, price=10.0, cost=9.0, cash=100_000.0, nav=100_000.0):
    positions = {CODE: SimpleNamespace(shares=quantity, price=price, cost=cost)} if quantity else {}
    return SimpleNamespace(positions=positions, locked={}, available_cash=cash, cash=cash, nav=nav)
