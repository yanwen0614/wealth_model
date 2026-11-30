"""按实际成交日解析沪深 A 股费用；佣金是调用者提供的券商假设。

历史断点（金额口径，仅沪深 A 股）：

- 印花税：2008-09-19 起卖出单边 0.001；2023-08-28 起减半为 0.0005。
- 过户费：2015-08-01 起沪深统一按成交金额 0.00002 双边；2022-04-29 起 0.00001 双边。

2015-08-01 之前沪市过户费按成交**面值** 0.3‰ 收取，本模块只有成交金额、没有面值，
无法用 ``transfer_fee_rate × amount`` 表达，因此显式拒绝而不是猜测。
"""

from collections.abc import Callable
from datetime import date, datetime

from backtest_core.contracts.config import CostConfig
from backtest_core.contracts.enums import Side
from backtest_core.policies.cost import AShareCostModel

__all__ = [
    "STAMP_TAX_HALVED_DATE",
    "SUPPORTED_START",
    "TRANSFER_FEE_AMOUNT_BASED_DATE",
    "TRANSFER_FEE_LOWERED_DATE",
    "build_cost_resolver",
    "calculate_historical_costs",
    "infer_market",
    "resolve_historical_costs",
]

# 印花税：2008-09-19 起单边 0.001；2023-08-28 起减半为 0.0005（财税 2023 年第 39 号）。
STAMP_TAX_HALVED_DATE = date(2023, 8, 28)
# 过户费：2022-04-29 起沪深由 0.00002 降至 0.00001 双边（中国结算 2022-04-28 公告）。
TRANSFER_FEE_LOWERED_DATE = date(2022, 4, 29)
# 过户费：2015-08-01 起沪深统一按成交金额 0.00002 双边（中国结算 2015-07-09 通知）。
TRANSFER_FEE_AMOUNT_BASED_DATE = date(2015, 8, 1)
# 金额口径可表达的最早日期：更早的沪市过户费按面值计，无法换算。
SUPPORTED_START = TRANSFER_FEE_AMOUNT_BASED_DATE

_MARKET_BY_SUFFIX = {".SH": "SSE_A", ".SZ": "SZSE_A"}


def infer_market(instrument_id: str) -> str:
    """按代码后缀判定 ``SSE_A`` / ``SZSE_A``；无法判定时显式报错。"""
    if not isinstance(instrument_id, str):
        raise ValueError(f"instrument_id must be a str, got {instrument_id!r}")  # noqa: TRY004
    code, sep, suffix = instrument_id.rpartition(".")
    if not sep or not code:
        raise ValueError(f"instrument_id must be '<code>.<SH|SZ>', got {instrument_id!r}")
    try:
        return _MARKET_BY_SUFFIX[f".{suffix}"]
    except KeyError:
        raise ValueError(
            f"unsupported market suffix in {instrument_id!r}: only .SH/.SZ are priced here"
        ) from None


def resolve_historical_costs(*, execution_date: date, market: str,
                             commission: CostConfig) -> CostConfig:
    """替换历史印花税和过户费，保留佣金及其余执行配置。"""
    if isinstance(execution_date, datetime) or not isinstance(execution_date, date):
        raise ValueError(f"execution_date must be a date, got {execution_date!r}")  # noqa: TRY004
    if execution_date < SUPPORTED_START:
        raise ValueError(
            f"execution_date before supported history ({SUPPORTED_START.isoformat()}): "
            f"{execution_date!r}；更早的沪市过户费按成交面值计，无法用金额费率表达"
        )
    if market not in ("SSE_A", "SZSE_A"):
        raise ValueError(f"market must be SSE_A or SZSE_A, got {market!r}")
    if not isinstance(commission, CostConfig):
        raise ValueError(f"commission must be CostConfig, got {commission!r}")  # noqa: TRY004
    values = commission.model_dump()
    values.update({
        "stamp_tax_rate": 0.0005 if execution_date >= STAMP_TAX_HALVED_DATE else 0.001,
        "transfer_fee_rate": (
            0.00001 if execution_date >= TRANSFER_FEE_LOWERED_DATE else 0.00002
        ),
    })
    return CostConfig(**values)


def build_cost_resolver(*, commission: CostConfig) -> Callable[[date, str], CostConfig]:
    """构造引擎 ``cost_config_resolver`` 回调：按 (执行日, 标的) 返回当日费率。

    引擎在每笔订单执行时逐单调用（含预算折算、容量截断与尾日清算）；
    未知市场后缀直接抛错，不做兜底猜测。
    """
    if not isinstance(commission, CostConfig):
        raise ValueError(f"commission must be CostConfig, got {commission!r}")  # noqa: TRY004

    def resolver(execution_date: date, instrument_id: str) -> CostConfig:
        return resolve_historical_costs(execution_date=execution_date,
                                        market=infer_market(instrument_id),
                                        commission=commission)

    return resolver


def calculate_historical_costs(*, execution_date: date, market: str, side: Side,
                               amount: float, commission: CostConfig) -> tuple[float, float, float]:
    """通过 core 的 AShareCostModel 计算费用，不在 adapter 复制公式。"""
    resolved = resolve_historical_costs(execution_date=execution_date, market=market,
                                        commission=commission)
    return AShareCostModel(resolved).calculate(side, amount)
