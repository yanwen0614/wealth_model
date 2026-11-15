"""cnn 订单路径 runner（B04）：缓存 + 行情 → 订单引擎 → 整段核验 → 结果对象。

数据流：``CnnPredictionAdapter``（B03，成交只消费 Prediction/exp_ret）
→ ``CnnOrderStrategy``（top_n 等权现金单）→ core ``run_account_backtest_from_orders``
（引擎内部以 MarketState 包装 provider 后按日回调）
→ ``evaluate_account`` 整段核验（逐键一致，不一致抛错，防两层口径分叉）。
ResultStore 复用 core ``io``（cnn 不自立存储口径）；注释只写"为什么"。
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import backtest_core
from backtest_core.contracts.account import AccountSnapshot
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import EventStatus
from backtest_core.contracts.result import SCHEMA_VERSION, EvaluationResult, MetricMethodology
from backtest_core.contracts.validation import ensure_calendar_date
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.evaluation import evaluate_account
from backtest_core.io import DEFAULT_CHUNK_SIZE, ResultStore, RunManifest

from backtest.cnn_adapter.account_semantics import build_account_semantics
from backtest.cnn_adapter.ca.corporate_actions import CorporateActionProvider, TaxPolicy
from backtest.cnn_adapter.ca.raw_market_provider import CnnRawMarketDataProvider
from backtest.cnn_adapter.common import SHANGHAI_TZ, npz_fingerprint
from backtest.cnn_adapter.execution_audit import (
    ExitOnlyStrategy,
    SuppressedOrder,
    build_terminal_plan,
    validate_terminal_execution,
)
from backtest.cnn_adapter.execution_ledger import (
    CompositeObserver,
    ExecutionLedgerObserver,
    write_raw_trades,
)
from backtest.cnn_adapter.market import CnnMarketDataProvider
from backtest.cnn_adapter.occupancy import ExecutionOccupancy
from backtest.cnn_adapter.order_strategy import CnnOrderStrategy
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON, CnnPredictionAdapter
from backtest.cnn_adapter.target_strategy import BoardCapTargetStrategy, CnnTargetOrderStrategy

__all__ = ["CnnBacktestOutcome", "StrategyBuildRequest", "StrategyBuildResult",
           "run_cnn_backtest", "write_cnn_result"]

# 订单入口标识（manifest provenance 事实，B05 血缘消费）
ORDER_ENTRY = "atomic_orders_cash_budget"

logger = logging.getLogger(__name__)

# 只有真实成交计入换手（与 core DefaultEvaluationEngine 同口径，不把 skipped/locked 计入）
_FILLED_STATUSES = frozenset({EventStatus.FILLED, EventStatus.FORCED_EXIT})


@dataclass(frozen=True)
class CnnBacktestOutcome:
    """B04 打包结果：账户整段 + 复算指标 + 清单 + 血缘 + 指纹."""

    result: EvaluationResult
    account_evaluation: Mapping[str, float]
    manifest: RunManifest
    provenance: Mapping[str, str]
    config_hash: str
    data_fingerprint: str
    buffer_evaluation: Mapping[str, float] | None = None
    evaluation_date: date | None = None
    settlement_end: date | None = None
    suppressed_orders: tuple[SuppressedOrder, ...] = ()
    # 收益口径拆解（账面 NAV / 现金 / 已实现 / 未实现 / 陈旧估值 / 退市停牌）。
    # ``account_evaluation["total_return"]`` 仍是账面 NAV 口径；本字段只提供分项，
    # 不替代它，也不把余仓当现金。
    account_semantics: Mapping[str, Any] | None = None
    end_state: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class StrategyBuildRequest:
    """``strategy_factory`` 的只读入参：策略构造所需事实，不含任何账户影子状态。

    为什么用请求对象而不是长参数表：新增策略实现（如分批骨架）需要 adapter、模式、
    占用观察者与全套策略参数；把这些打包后，runner 的旧构造路径可以原样保留，
    工厂只需消费一份快照。
    """

    adapter: CnnPredictionAdapter
    mode: str
    occupancy: object | None
    target_size: int
    sell_buffer: int
    exit_on_nonpositive: bool
    exit_threshold: float
    strong_buy_threshold: float
    min_edge: float
    min_edge_tail_ratio: float
    stop_half: float | None
    stop_full: float | None
    rank_universe_lookup: object
    buy_eligible_lookup: object
    buy_budget_denominator: str
    top_n: int
    ic_gate: object | None
    pred_cache: Mapping
    parquet_path: str
    signal_days: tuple[date, ...]
    execution_days: tuple[date, ...]


@dataclass(frozen=True)
class StrategyBuildResult:
    """``strategy_factory`` 的显式返回：策略实例 + 组合名额（用于 core PortfolioConfig）。"""

    strategy: object
    portfolio_top_n: int | None = None
    strategy_config_identity: Mapping | None = None


def _canonical_strategy_identity(value):
    """独立复制规范 JSON 配置；不把对象 repr 或非字符串键当身份。"""
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("strategy identity keys must be strings")
        return {key: _canonical_strategy_identity(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_strategy_identity(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    raise ValueError("strategy identity must contain only finite canonical JSON values")


def _resolve_factory_result(built: object) -> StrategyBuildResult:
    """工厂返回策略实例或 ``StrategyBuildResult``；两种形态都校验 ``orders_for`` 存在。"""
    resolved = built if isinstance(built, StrategyBuildResult) else StrategyBuildResult(strategy=built)
    if resolved.strategy_config_identity is not None:
        if not isinstance(resolved.strategy_config_identity, Mapping) or not resolved.strategy_config_identity:
            raise ValueError("strategy_config_identity must be a nonempty mapping or None")
        resolved = replace(resolved, strategy_config_identity=_canonical_strategy_identity(resolved.strategy_config_identity))
    if not callable(getattr(resolved.strategy, "orders_for", None)):
        raise TypeError(
            "strategy_factory must return an object exposing orders_for, "
            f"got {type(resolved.strategy).__name__}")
    if resolved.portfolio_top_n is not None and (
            isinstance(resolved.portfolio_top_n, bool)
            or not isinstance(resolved.portfolio_top_n, int)
            or resolved.portfolio_top_n < 1):
        raise ValueError(f"portfolio_top_n must be a positive int or None, got {resolved.portfolio_top_n!r}")
    return resolved


class _IdentityObserver:
    """空 observer：仅用于让引擎在旁路证据场景下给 TradeEvent 补齐身份列。"""

    def on_update(self, update) -> None:
        del update


class _ResearchFeedbackGuard:
    """新路径先去重再扇出，避免旧回调把occupancy回退。"""

    def __init__(self, observer):
        from backtest.cnn_adapter.dynamic_targets import feedback_fingerprint

        self.observer, self.seen, self.sequence = observer, {}, 0
        self.fingerprint = feedback_fingerprint

    def on_update(self, update):
        fingerprint = self.fingerprint(update)
        key = (update.sequence_no, fingerprint)
        if update.event_id in self.seen:
            if self.seen[update.event_id] != key:
                raise ValueError("contradictory research feedback identity")
            return
        if update.sequence_no <= self.sequence:
            raise ValueError("research feedback sequence moved backwards")
        self.seen[update.event_id], self.sequence = key, update.sequence_no
        self.observer.on_update(update)


def _config_hash(payload: Mapping) -> str:
    """归一化 sha1：键排序 JSON，同输入跨进程稳定."""
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, default=str)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _label_quality_metadata(pred_cache: Mapping) -> dict[str, str]:
    """报告标签覆盖，不从有限预测值推造真值或 RankIC。"""
    true_values = pred_cache.get("true_ret")
    labeled_rows = 0
    if true_values is not None:
        for raw_value in true_values:
            try:
                labeled_rows += int(isfinite(float(raw_value)))
            except (TypeError, ValueError, OverflowError):
                continue
    availability = pred_cache.get("label_availability")
    if availability is None:
        label_state = "not_loaded" if true_values is None else ("loaded" if labeled_rows else "unknown")
    else:
        if len(availability) != len(pred_cache["exp_ret"]):
            raise ValueError("label_availability length must match exp_ret")
        states = {str(value.decode() if isinstance(value, bytes) else value) for value in availability}
        label_state = next(iter(states)) if len(states) == 1 else "mixed"
    quality_status = "available" if labeled_rows else "not_available"
    rank_ic_status = "not_computed" if labeled_rows else "not_available"
    return {
        "label_availability": label_state,
        "labeled_rows": str(labeled_rows),
        "quality_metrics_status": quality_status,
        "rank_ic": rank_ic_status,
    }


def _resolver_identity(
    resolver: Callable[[date, str], CostConfig] | Callable[[StrategyBuildRequest], object] | None,
) -> str:
    """resolver 的可哈希身份：callable 本身不可哈希，用 ``module.qualname`` 落血缘。"""
    if resolver is None:
        return "static"
    module = getattr(resolver, "__module__", None) or type(resolver).__module__
    qualname = getattr(resolver, "__qualname__", None) or type(resolver).__qualname__
    return f"{module}.{qualname}"


def _lookup_identity(lookup: object) -> str:
    """当日股票池的可哈希身份：Mapping 取内容指纹，callable 取 ``module.qualname``。"""
    if isinstance(lookup, Mapping):
        digest = hashlib.sha1(
            json.dumps([[str(k), sorted(map(str, v))] for k, v in sorted(
                lookup.items(), key=lambda kv: str(kv[0]))],
                ensure_ascii=False).encode("utf-8")).hexdigest()
        return f"mapping:{digest}"
    module = getattr(lookup, "__module__", None) or type(lookup).__module__
    qualname = getattr(lookup, "__qualname__", None) or type(lookup).__qualname__
    return f"{module}.{qualname}"


def _snapshot_state(snapshot) -> dict[str, Any]:
    """期末账户状态（跨折携带口径）：余仓按代码保留，绝不折算成现金。"""
    positions: dict[str, dict[str, Any]] = {}
    market_value = 0.0
    for code, position in sorted(snapshot.positions.items()):
        if position.shares <= 0:
            continue
        market_value += float(position.market_value or 0.0)
        positions[code] = {
            "shares": int(position.shares),
            "price": None if position.price is None else float(position.price),
            "market_value": None if position.market_value is None else float(position.market_value),
            "cost": float(position.cost),
        }
    return {
        "date": snapshot.date.isoformat(),
        "nav": float(snapshot.nav),
        "cash": float(snapshot.cash),
        "receivables_value": float(snapshot.receivables_value),
        "unlisted_value": float(sum(
            float(item.market_value) for item in snapshot.unlisted_entitlements.values()
        )),
        "position_market_value": market_value,
        "positions": positions,
        "carry_policy": "carried_positions_not_converted_to_cash",
    }


def _verify_account_metrics(evaluated: Mapping[str, float], engine: Mapping[str, float]) -> None:
    """整段核验：快照复算与引擎 account_metrics 键集/数值一致，任一漂移显式失败."""
    if set(evaluated) != set(engine):
        mismatch = sorted(set(evaluated) ^ set(engine))
        raise ValueError(f"evaluate_account/engine account_metrics key mismatch: {mismatch}")
    for key, value in evaluated.items():
        if not isclose(value, engine[key], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"account metric {key!r} mismatch: evaluate_account={value!r} engine={engine[key]!r}"
            )


def _build_ic_gate(pred_cache: Mapping, execution_days: Sequence[date],
                   ic_gate_window: int | None, ic_gate_min_ic: float | None):
    """rolling 模式的 IC 门槛：仅在实际请求时构造（默认 None 走旧路径零变化）。"""
    from backtest.cnn_adapter.order_strategy import RollingIcGate
    return RollingIcGate(
        pred_cache["exp_ret"], pred_cache["true_ret"],
        pred_cache["dates"], pred_cache["codes"],
        window=ic_gate_window or 10, min_ic=ic_gate_min_ic or 0.02,
        horizon=PREDICTED_HORIZON, trading_calendar=execution_days,
    )


def _assemble_observer(occupancy: ExecutionOccupancy | None,
                       extra_observers: Sequence[object] | None,
                       ledger: ExecutionLedgerObserver | None,
                       need_identities: bool):
    """观察者扇出：默认 ``None`` 即返回 ``occupancy``（旧路径逐位不变）。

    顺序固定为「占用 → 额外 observer → ledger」，让占用集先更新，后续 observer 看到的
    都是同一条已结算后的更新；任一 observer 抛错由 core 中止引擎（不吞异常）。
    """
    members: list[object] = []
    if occupancy is not None:
        members.append(occupancy)
    if extra_observers is not None:
        if isinstance(extra_observers, (str, bytes)) or not isinstance(extra_observers, Sequence):
            raise TypeError("extra_observers must be a sequence of ExecutionObserver or None")
        members.extend(extra_observers)
    if ledger is not None:
        members.append(ledger)
    elif need_identities and not members:
        # 只需 TradeEvent 身份列（如 trades_raw）时也要挂一个空 observer，否则 core 不回填身份。
        members.append(_IdentityObserver())
    if not members:
        return None
    if len(members) == 1 and occupancy is not None and members[0] is occupancy:
        return occupancy
    return CompositeObserver(members)


def run_cnn_backtest(*, pred_cache: Mapping, parquet_path: str,
                     dates: Sequence[date] | None = None, top_n: int = 10,
                     initial_capital: float = 1_000_000.0, model_name: str = "cnn_transformer",
                     checkpoint: str = "unknown", bins_version: str = "unknown",
                     eval_script_version: str = "unknown", epoch=None, ohlc_path=None,
                     st_codes=None, run_id: str | None = None,
                     methodology: MetricMethodology | None = None,
                     verify_account_metrics: bool = True, mode: str = "rolling",
                      commission_rate_buy: float | None = None,
                      commission_rate_sell: float | None = None,
                      min_commission: float | None = None,
                      stamp_tax_rate: float | None = None,
                      transfer_fee_rate: float | None = 0.00001,
                       target_size: int = 100,
                      sell_buffer: int = 500, exit_on_nonpositive: bool = False,
                      exit_threshold: float = 0.0,
                      strong_buy_threshold: float = 0.0,
                      min_edge: float = 0.0,
                      min_edge_tail_ratio: float = 0.3,
                      stop_half: float | None = None,
                      stop_full: float | None = None,
                      rank_universe_lookup: Mapping[date, frozenset[str]] | Callable[[date], frozenset[str]] | None = None,
                      buy_eligible_lookup: Mapping[date, frozenset[str]] | Callable[[date], frozenset[str]] | None = None,
                       buy_budget_denominator: str = "actual",
                       board_prefix: str = "688",
                       board_cap: int | None = None,
                        ic_gate_window: int | None = None,
                       ic_gate_min_ic: float | None = None,
                        cost_config_resolver: Callable[[date, str], CostConfig] | None = None,
                        execution_config: ExecutionConfig | None = None,
                        execution_calendar: Sequence[date] | None = None,
                        evaluation_end: date | None = None,
                          raw_market_path: str | Path | None = None,
                          corporate_action_provider: CorporateActionProvider | None = None,
                          corporate_action_tax_policy: TaxPolicy = "pretax",
                          require_known_share_tax: bool = False,
                          period_id: str | None = None,
                        verified_execution_states: Mapping[tuple[str, date], Mapping[str, object]] | None = None,
                        strategy_factory: Callable[[StrategyBuildRequest], object] | None = None,
                        extra_observers: Sequence[object] | None = None,
                        ledger_path: str | Path | None = None,
                        raw_trades_path: str | Path | None = None,
                        maintain_main_missing_signals: bool = False,
                        coordinated_terminal: bool = False,
                        ) -> CnnBacktestOutcome:
    """cnn 订单路径端到端：组装 adapter/策略 → core 引擎 → 整段核验 → 打包结果.

    ``dates`` 默认为缓存全部归属日；显式传入时必须为缓存子集（误传日期 fail-fast，
    不依赖 B03 空元组告警）；``run_id`` 格式待 B05 对齐，缺省派生自模型标识。

    ``mode`` 选策略：``rolling``（top_n 等权）为旧行为；``target`` 走滞后带目标持仓
    （``top_n`` 被忽略，持仓规模取 ``target_size``；rolling 下 target 五参被忽略）。
    ``cost_config_resolver``（可选，默认 None 行为零变化）：按 ``(execution_date, instrument_id)``
    解析成交日 ``CostConfig`` 的回调（如 ``historical_costs.build_cost_resolver``），
    引擎在每笔订单执行（含预算折算、容量截断与尾日清算）时逐单调用；回调非可调用或返回
    非 ``CostConfig`` 由引擎显式拒绝。callable 不可哈希，故进 ``config_hash`` 的是
    ``_resolver_identity`` 的稳定字符串而非回调本身。
    费用前四参默认 ``None`` 即 core ``CostConfig`` 默认（旧行为零变化）；显式值逐项覆盖。
    ``transfer_fee_rate`` 默认 ``0.00001``（过户费万1双边，A股实盘口径；2023-08-28 起印花税为卖出单边万5，
    core 默认佣金万2/min5/印花万5与之一致）；传 ``None`` 回退 core 默认 0.0（无过户费旧口径）。
    滑点一律走 core σ-ADV v1（``CostConfig`` 默认，不做逐项覆盖）。
    ``corporate_action_tax_policy`` 默认 ``pretax``；20% 选项仅是现金分红压力情景，非实际个人税结果。
    ``require_known_share_tax`` 开启时，遇到未知送转税务会拒绝运行；默认结果会在 provenance 明示税务覆盖不完整。
    target 模式另有两道买入门槛（均为策略层参数，不进 core）：``strong_buy_threshold`` 全带门槛、
    ``min_edge`` + ``min_edge_tail_ratio`` 尾部门槛（默认后30%）；0.0 均为关闭。

    ``strategy_factory``（可选，默认 ``None`` 逐位保留现有构造路径）：接收
    :class:`StrategyBuildRequest`，返回实现 ``orders_for`` 的策略对象或
    :class:`StrategyBuildResult`（可同时覆盖 ``PortfolioConfig.top_n``）。
    工厂身份进 ``config_hash``（策略语义可变；不进会让两套不同策略共享哈希、破坏
    复现血缘）。**注意：``config_hash`` 不是等价性证明**——工厂路径与默认路径哈希
    必然不同（哪怕行为一致），反之哈希相同也不保证逐笔一致。等价性必须用
    **逐日 NAV + 逐笔成交全字段比对**证明。
    ``extra_observers``（可选）按注册顺序追加到 core 观察者扇出；``ledger_path``
    落 ``ledger.jsonl`` 可重放证据，``raw_trades_path`` 落 ``TradeEvent`` 全字段旁证
    （两条路径只影响产物位置，不进哈希）。以上参数默认 ``None`` 时 ``observer``
    与旧路径逐位一致（公司行动链路仍只挂 ``ExecutionOccupancy``）。

    ``board_cap``（可选，默认 ``None`` = 不限板块暴露，零漂移）：仅 ``mode="target"``
    生效，此时默认策略改为 :class:`BoardCapTargetStrategy`，按
    ``board_prefix``（默认 ``688``）限制**新买入的板块只数**。上限是绝对只数，与
    当日实际持仓数无关；同批买单在下单时累加计数（空仓建仓日也不会超限）；不强制
    卖出已超限持仓。与 ``strategy_factory`` 互斥（工厂已接管构造）。启用时
    ``config_hash`` 会追加 ``board_cap``（``backtest.json`` 不记录该字段，臂身份
    由 sidecar 承担）。
    """
    if not isinstance(initial_capital, (int, float)) or not initial_capital > 0.0:
        raise ValueError(f"initial_capital must be positive, got {initial_capital!r}")
    for switch in (maintain_main_missing_signals, coordinated_terminal):
        if type(switch) is not bool:
            raise TypeError("research maintenance/terminal switches must be bool")
        if switch and (strategy_factory is None or execution_calendar is None or evaluation_end is None):
            raise ValueError("research switches require explicit factory, execution calendar and evaluation end")
    adapter = CnnPredictionAdapter(pred_cache, model_name=model_name, checkpoint=checkpoint,
                                   bins_version=bins_version, eval_script_version=eval_script_version,
                                   epoch=epoch)
    available = set(adapter.available_dates)
    signal_days = tuple(adapter.available_dates) if dates is None else tuple(dates)
    if not signal_days:
        raise ValueError("dates must be a non-empty sequence")
    for day in signal_days:
        ensure_calendar_date(day, "dates item")
        if day not in available:
            raise ValueError(f"dates {day!r} 不在预测缓存覆盖内，拒绝误传日期（fail-fast）")
    if signal_days != tuple(sorted(set(signal_days))):
        raise ValueError("signal dates must be strictly increasing and unique")
    if corporate_action_provider is not None and not isinstance(corporate_action_provider, CorporateActionProvider):
        raise ValueError("corporate_action_provider must be a CorporateActionProvider or None")
    if corporate_action_provider is not None and (period_id is None or not period_id.strip()):
        raise ValueError("company-action accounting requires an explicit period_id")
    if corporate_action_tax_policy not in ("pretax", "cash_dividend_20pct_stress"):
        raise ValueError(f"unsupported corporate action tax policy: {corporate_action_tax_policy!r}")
    if not isinstance(require_known_share_tax, bool):
        raise TypeError("require_known_share_tax must be bool")
    if corporate_action_tax_policy != "pretax" and corporate_action_provider is None:
        raise ValueError("a non-pretax corporate action policy requires a corporate_action_provider")
    tax_metadata = (corporate_action_provider.tax_metadata(corporate_action_tax_policy)
                    if corporate_action_provider is not None else {
                        "corporate_action_tax_policy": "pretax",
                        "corporate_action_tax_scope": "cash_dividend_only",
                        "corporate_action_cash_tax_is_actual": "false",
                        "corporate_action_share_tax_status": "not_applicable",
                        "corporate_action_share_tax_unknown_events": "none",
                        "corporate_action_tax_completeness": "cash_dividend_only",
                        "corporate_action_after_tax_result_status": "not_actual_tax_policy",
                    })
    if (require_known_share_tax and
            tax_metadata["corporate_action_share_tax_status"] == "unknown"):
        unknown_events = tax_metadata["corporate_action_share_tax_unknown_events"]
        raise ValueError(f"unknown share tax prevents complete-tax backtest: {unknown_events}")
    corporate_action_fingerprint = (
        corporate_action_provider.fingerprint if corporate_action_provider is not None else "none"
    )
    terminal_plan = None
    execution_days = signal_days
    if execution_calendar is not None:
        execution_days = tuple(execution_calendar)
        if not execution_days or execution_days != tuple(sorted(set(execution_days))):
            raise ValueError("execution_calendar must be non-empty, strictly increasing, and unique")
        for day in execution_days:
            ensure_calendar_date(day, "execution_calendar item")
        if not set(signal_days).issubset(execution_days) or not set(signal_days).issubset(
            day for day in execution_days if day <= (evaluation_end or execution_days[-1])
        ):
            raise ValueError("signal dates must be within the execution calendar and evaluation period")
        if evaluation_end is None or raw_market_path is None:
            raise ValueError("terminal execution requires evaluation_end and explicit raw_market_path")
        terminal_plan = build_terminal_plan(execution_days, evaluation_end, buffer_days=3)
        if terminal_plan.evaluation_date not in signal_days:
            raise ValueError("E-day prediction must remain in signal dates for audit and buy suppression")
        if terminal_plan.calendar[0] >= signal_days[0]:
            raise ValueError("execution_calendar must begin with the prior-close initial-capital anchor")
        corporate_dates = frozenset(
            (event.instrument_id, event.ex_date) for event in corporate_action_provider.events
            if event.ex_date is not None
        ) if corporate_action_provider is not None else frozenset()
        provider = CnnRawMarketDataProvider(
            raw_market_path, signal_start=signal_days[0], signal_end=terminal_plan.evaluation_date,
            execution_end=terminal_plan.settlement_end, corporate_action_dates=corporate_dates,
            verified_states=verified_execution_states,
        )
    else:
        if evaluation_end is not None or raw_market_path is not None or corporate_action_provider is not None:
            raise ValueError("raw execution and company actions require execution_calendar")
        provider = CnnMarketDataProvider(parquet_path, ohlc_path=ohlc_path, st_codes=st_codes)
    if mode not in ("rolling", "target"):
        raise ValueError(f"mode must be 'rolling' or 'target', got {mode!r}")
    if board_cap is not None:
        # 板块上限只在 target 模式有注入点（rolling 无买入带/状态计数的等价语义）。
        if mode != "target":
            raise ValueError(f"board_cap requires mode='target', got {mode!r}")
        if isinstance(board_cap, bool) or not isinstance(board_cap, int) or board_cap <= 0:
            raise ValueError(f"board_cap must be a positive int or None, got {board_cap!r}")
        if strategy_factory is not None:
            raise ValueError(
                "board_cap 与 strategy_factory 不可同时使用：工厂已完全接管策略构造，"
                "板块上限需由工厂自行实现（避免两套策略语义静默叠加）")
        if not isinstance(board_prefix, str) or not board_prefix.strip():
            raise ValueError(f"board_prefix must be a non-empty string, got {board_prefix!r}")
    # 费用只覆盖显式值（None 即 core 默认，不依赖 core 默认值语义）；负阈值由策略 raise。
    cost_kwargs: dict = {}
    if commission_rate_buy is not None:
        cost_kwargs["commission_rate_buy"] = commission_rate_buy
    if commission_rate_sell is not None:
        cost_kwargs["commission_rate_sell"] = commission_rate_sell
    if min_commission is not None:
        cost_kwargs["min_commission"] = min_commission
    if stamp_tax_rate is not None:
        cost_kwargs["stamp_tax_rate"] = stamp_tax_rate
    if transfer_fee_rate is not None:
        cost_kwargs["transfer_fee_rate"] = transfer_fee_rate
    cost_config = CostConfig(**cost_kwargs)
    # 原始价 + 公司行动链路会产出 AccountView 不可见的未上市送转权益；这些权益在上市
    # 当日变成持仓，若不提前占名额就会与新买入叠加突破持仓上限。占用集由 core 观察者
    # 提供（只读 post_state），其余链路没有此类权益，保持零行为变化。
    occupancy = ExecutionOccupancy() if corporate_action_provider is not None else None
    ic_gate = None
    strategy_identity = None
    if strategy_factory is not None:
        if mode != "target" and (ic_gate_window is not None or ic_gate_min_ic is not None):
            ic_gate = _build_ic_gate(pred_cache, execution_days, ic_gate_window, ic_gate_min_ic)
        request = StrategyBuildRequest(
            adapter=adapter, mode=mode, occupancy=occupancy, target_size=target_size,
            sell_buffer=sell_buffer, exit_on_nonpositive=exit_on_nonpositive,
            exit_threshold=exit_threshold, strong_buy_threshold=strong_buy_threshold,
            min_edge=min_edge, min_edge_tail_ratio=min_edge_tail_ratio,
            stop_half=stop_half, stop_full=stop_full,
            rank_universe_lookup=rank_universe_lookup,
            buy_eligible_lookup=buy_eligible_lookup,
            buy_budget_denominator=buy_budget_denominator, top_n=top_n, ic_gate=ic_gate,
            pred_cache=pred_cache, parquet_path=parquet_path, signal_days=signal_days,
            execution_days=execution_days,
        )
        built = _resolve_factory_result(strategy_factory(request))
        strategy = built.strategy
        strategy_identity = built.strategy_config_identity
        if getattr(strategy, "terminal_orders_managed", False) and not coordinated_terminal:
            raise ValueError("this factory strategy requires coordinated_terminal=True")
        if getattr(strategy, "requires_main_maintenance", False) and not maintain_main_missing_signals:
            raise ValueError("this factory strategy requires main missing-signal maintenance")
        default_top_n = target_size if mode == "target" else top_n
        portfolio_top_n = built.portfolio_top_n if built.portfolio_top_n is not None else default_top_n
    elif mode == "target":
        strategy_cls = BoardCapTargetStrategy if board_cap is not None else CnnTargetOrderStrategy
        strategy = strategy_cls(adapter, target_size=target_size,
                                          sell_buffer=sell_buffer,
                                          exit_on_nonpositive=exit_on_nonpositive,
                                          exit_threshold=exit_threshold,
                                          strong_buy_threshold=strong_buy_threshold,
                                          min_edge=min_edge,
                                          min_edge_tail_ratio=min_edge_tail_ratio,
                                          stop_half=stop_half,
                                          stop_full=stop_full,
                                          occupancy=occupancy,
                                          rank_universe_lookup=rank_universe_lookup,
                                          buy_eligible_lookup=buy_eligible_lookup,
                                          buy_budget_denominator=buy_budget_denominator,
                                          **({"board_prefix": board_prefix,
                                              "board_cap": board_cap}
                                             if board_cap is not None else {}))
        portfolio_top_n = target_size
    else:
        if ic_gate_window is not None or ic_gate_min_ic is not None:
            ic_gate = _build_ic_gate(pred_cache, execution_days, ic_gate_window, ic_gate_min_ic)
        strategy = CnnOrderStrategy(adapter, top_n=top_n, ic_gate=ic_gate, occupancy=occupancy)
        portfolio_top_n = top_n
    resolved_methodology = methodology if methodology is not None else MetricMethodology()
    if not isinstance(resolved_methodology, MetricMethodology):
        raise ValueError(  # noqa: TRY004
            f"methodology must be a MetricMethodology or None, got {methodology!r}"
        )
    resolved_run_id = run_id if run_id is not None else f"{model_name}@{checkpoint}#top{top_n}"
    if not resolved_run_id.strip():
        raise ValueError(f"run_id must be a non-empty string, got {run_id!r}")
    resolved_execution_config = execution_config if execution_config is not None else ExecutionConfig()
    if not isinstance(resolved_execution_config, ExecutionConfig):
        raise ValueError(f"execution_config must be an ExecutionConfig or None, got {execution_config!r}")  # noqa: TRY004
    terminal_strategy = None
    if terminal_plan is not None:
        validate_terminal_execution(resolved_execution_config, PortfolioConfig(top_n=portfolio_top_n))
        if coordinated_terminal:
            bound = extra_observers is not None and any(
                item is strategy or getattr(item, "strategy", None) is strategy for item in extra_observers)
            if (strategy_identity is None or not bound or not getattr(strategy, "terminal_orders_managed", False)
                    or getattr(strategy, "terminal_plan", None) != terminal_plan):
                raise ValueError("coordinated terminal requires identity, matching plan and exact strategy observer")
        terminal_strategy = (ExitOnlyStrategy(strategy, terminal_plan, coordinated=True) if coordinated_terminal
                             else ExitOnlyStrategy(strategy, terminal_plan))
        strategy = terminal_strategy
    action_hook = (
        (lambda day: corporate_action_provider.account_operations_for_day(
            day, period_id=period_id, tax_policy=corporate_action_tax_policy,
        ))
        if corporate_action_provider is not None and period_id is not None else None
    )
    ledger = ExecutionLedgerObserver(ledger_path) if ledger_path is not None else None
    observer = _assemble_observer(occupancy, extra_observers, ledger,
                                  need_identities=raw_trades_path is not None)
    if coordinated_terminal:
        observer = _ResearchFeedbackGuard(observer)
    maintenance = terminal_plan.buffer_dates if terminal_plan is not None else ()
    if maintain_main_missing_signals:
        if terminal_plan is None:
            raise ValueError("main maintenance requires an explicit terminal plan")
        signal_set = set(signal_days)
        maintenance = tuple(sorted(set(maintenance) | {
            day for day in execution_days if signal_days[0] <= day <= terminal_plan.evaluation_date
            and day not in signal_set}))
    try:
        result = run_account_backtest_from_orders(
            dates=execution_days, execution_calendar=execution_days, signal_dates=signal_days,
            maintenance_dates=maintenance,
            evaluation_end=terminal_plan.evaluation_date if terminal_plan is not None else None,
            anchor_date=execution_days[0] if terminal_plan is not None else None,
            account_actions_provider=action_hook,
            strategy=strategy, market=provider,
            execution_config=resolved_execution_config, portfolio_config=PortfolioConfig(top_n=portfolio_top_n),
            cost_config=cost_config, cost_config_resolver=cost_config_resolver,
            methodology=resolved_methodology, run_id=resolved_run_id,
            model_id=model_name, initial_capital=float(initial_capital),
            signal_time_of_day=time(15, 0), observer=observer,
        )
    finally:
        if ledger is not None:
            ledger.close()
    if raw_trades_path is not None:
        write_raw_trades(raw_trades_path, result.trades)
    if terminal_plan is None:
        main_snapshots = result.account_snapshots
        main_initial = float(initial_capital)
        buffer_evaluation = None
        main_trades = result.trades
    else:
        evaluation_snapshot = next(
            item for item in result.account_snapshots if item.date == terminal_plan.evaluation_date
        )
        main_snapshots = tuple(
            item for item in result.account_snapshots
            if execution_days[0] < item.date <= terminal_plan.evaluation_date
        )
        main_initial = float(initial_capital)
        buffer_snapshots = tuple(
            item for item in result.account_snapshots
            if terminal_plan.evaluation_date < item.date <= terminal_plan.settlement_end
        )
        buffer_trades = tuple(
            event for event in result.trades if event.execution_time.date() > terminal_plan.evaluation_date
        )
        buffer_evaluation = evaluate_account(
            buffer_snapshots, result.methodology, initial_capital=evaluation_snapshot.nav,
            trade_amounts=tuple(event.amount for event in buffer_trades if event.status in _FILLED_STATUSES),
        )
        main_trades = tuple(
            event for event in result.trades if event.execution_time.date() <= terminal_plan.evaluation_date
        )
    filled_amounts = tuple(event.amount for event in main_trades if event.status in _FILLED_STATUSES)
    account_evaluation = evaluate_account(
        main_snapshots, result.methodology, initial_capital=main_initial, trade_amounts=filled_amounts,
    )
    if verify_account_metrics:
        _verify_account_metrics(account_evaluation, result.account_metrics)
    account_semantics = None
    full_snapshots = bool(main_snapshots) and all(
        isinstance(item, AccountSnapshot) for item in main_snapshots)
    if full_snapshots:
        semantics_market = None if terminal_plan is None else provider
        semantics_calendar = execution_days if terminal_plan is not None else None
        snapshot_warnings = tuple(getattr(result, "warnings", ()))
        account_semantics = build_account_semantics(
            main_snapshots, initial_capital=main_initial,
            trades=result.trades, basis_snapshots=result.account_snapshots,
            market=semantics_market,
            calendar=semantics_calendar, warnings=snapshot_warnings, label="evaluation",
        )
        if terminal_plan is not None and buffer_snapshots:
            # 缓冲期账户起点是 E 日 NAV，但卖出的是主段买入的持仓：成本基准必须取全历史快照，
            # 已实现损益只用 segment_start 之后的增量。
            buffer_semantics = build_account_semantics(
                buffer_snapshots, initial_capital=main_initial,
                trades=result.trades, basis_snapshots=result.account_snapshots,
                market=provider,
                calendar=execution_days, warnings=snapshot_warnings,
                label="settlement_buffer",
                segment_start=terminal_plan.evaluation_date,
                nav_baseline=float(evaluation_snapshot.nav),
            )
            account_semantics = dict(account_semantics)
            account_semantics["settlement_buffer"] = buffer_semantics
    end_state = None
    if full_snapshots:
        end_state = _snapshot_state(main_snapshots[-1])
    data_fingerprint = npz_fingerprint(dict(pred_cache))
    cost_payload: dict = {"commission_rate_buy": commission_rate_buy,
                          "commission_rate_sell": commission_rate_sell,
                          "min_commission": min_commission,
                          "stamp_tax_rate": stamp_tax_rate,
                          "transfer_fee_rate": transfer_fee_rate}
    # 默认无 resolver 时不新增键：旧对照的 config_hash 逐位不变（可复现）。
    if cost_config_resolver is not None:
        cost_payload["cost_config_resolver"] = _resolver_identity(cost_config_resolver)
    # 股票池参数同理：仅在实际启用时进 config_hash，默认 None/'actual' 保持旧哈希。
    if rank_universe_lookup is not None:
        cost_payload["rank_universe_lookup"] = _lookup_identity(rank_universe_lookup)
    if buy_eligible_lookup is not None:
        cost_payload["buy_eligible_lookup"] = _lookup_identity(buy_eligible_lookup)
    if buy_budget_denominator != "actual":
        cost_payload["buy_budget_denominator"] = buy_budget_denominator
    # 策略工厂改变语义，必须进哈希；证据落盘路径只影响输出位置，不进哈希。
    if strategy_factory is not None:
        cost_payload["strategy_factory"] = _resolver_identity(strategy_factory)
    if strategy_identity is not None:
        cost_payload["strategy_config_identity"] = strategy_identity
    if maintain_main_missing_signals:
        cost_payload["maintain_main_missing_signals"] = True
    if coordinated_terminal:
        cost_payload["coordinated_terminal"] = True
    # 板块上限同理：仅实际启用时进哈希，默认 None 保持旧 config_hash 逐位不变。
    if board_cap is not None:
        cost_payload["board_cap"] = {"prefix": board_prefix, "cap": int(board_cap)}
    config_hash = _config_hash({"top_n": top_n, "horizon": PREDICTED_HORIZON,
                                "initial_capital": float(initial_capital), "model_name": model_name,
                                "checkpoint": checkpoint, "epoch": epoch, "bins_version": bins_version,
                                "eval_script_version": eval_script_version,
                                 "start": signal_days[0].isoformat(),
                                 "end": signal_days[-1].isoformat(), "count": len(signal_days),
                                 "execution_start": execution_days[0].isoformat(),
                                 "execution_end": execution_days[-1].isoformat(),
                                 "evaluation_end": terminal_plan.evaluation_date.isoformat() if terminal_plan else None,
                                  "period_id": period_id,
                                  "corporate_action_tax_policy": corporate_action_tax_policy,
                                  "corporate_action_fingerprint": corporate_action_fingerprint,
                                  "require_known_share_tax": require_known_share_tax,
                                 "raw_market_path": str(raw_market_path) if raw_market_path is not None else None,
                                 "mode": mode, **cost_payload, "target_size": target_size,
                                 "sell_buffer": sell_buffer,
                                 "exit_on_nonpositive": exit_on_nonpositive,
                                 "exit_threshold": exit_threshold,
                                 "strong_buy_threshold": strong_buy_threshold,
                                 "min_edge": min_edge,
                                 "min_edge_tail_ratio": min_edge_tail_ratio,
                                  "stop_half": stop_half,
                                  "stop_full": stop_full,
                                  "ic_gate_window": ic_gate_window,
                                  "ic_gate_min_ic": ic_gate_min_ic})
    provenance = {key: value for key, value in adapter.provenance.items() if value.strip()}
    provenance.update({"run_id": resolved_run_id, "order_entry": ORDER_ENTRY, "top_n": str(top_n),
                        "initial_capital": str(float(initial_capital)), "config_hash": config_hash,
                        "data_fingerprint": data_fingerprint, "mode": mode,
                        "corporate_action_fingerprint": corporate_action_fingerprint,
                        "cost_config_source": ("execution_date_resolver"
                                               if cost_config_resolver is not None else "static")})
    provenance.update(tax_metadata)
    if strategy_identity is not None:
        provenance["strategy_config_identity"] = json.dumps(strategy_identity, sort_keys=True, allow_nan=False)
    if maintain_main_missing_signals:
        provenance["maintain_main_missing_signals"] = "true"
    if coordinated_terminal:
        provenance["coordinated_terminal"] = "true"
    provenance.update(_label_quality_metadata(pred_cache))
    merged = {**dict(result.provenance), **provenance}
    manifest = RunManifest(schema_version=SCHEMA_VERSION, engine_version=backtest_core.__version__,
                           policy_version="v1", run_id=resolved_run_id, model_id=model_name,
                           config_hash=config_hash, data_fingerprint=data_fingerprint,
                           methodology=result.methodology,
                           created_at=datetime.now(SHANGHAI_TZ), trades_location="result",
                           layer="account")
    if terminal_plan is not None:
        provenance.update({
            "evaluation_date": terminal_plan.evaluation_date.isoformat(),
            "settlement_end": terminal_plan.settlement_end.isoformat(),
            "anchor_date": execution_days[0].isoformat(),
            "execution_calendar_count": str(len(execution_days)),
        })
        merged.update(provenance)
    return CnnBacktestOutcome(result=replace(result, provenance=merged),
                              account_evaluation=dict(account_evaluation), manifest=manifest,
                              provenance=provenance, config_hash=config_hash,
                              data_fingerprint=data_fingerprint,
                              buffer_evaluation=buffer_evaluation,
                              evaluation_date=terminal_plan.evaluation_date if terminal_plan else None,
                              settlement_end=terminal_plan.settlement_end if terminal_plan else None,
                              suppressed_orders=(terminal_strategy.suppressed_orders
                                                 if terminal_strategy is not None else ()),
                              account_semantics=account_semantics,
                              end_state=end_state)


def write_cnn_result(outcome: CnnBacktestOutcome, out_dir: str | Path, *,
                     chunk_size: int = DEFAULT_CHUNK_SIZE) -> Path:
    """写三件套（manifest.json/metrics.json/trades.parquet）并返回结果目录（透传 core ResultStore）."""
    if not isinstance(outcome, CnnBacktestOutcome):
        raise ValueError(f"outcome must be a CnnBacktestOutcome, got {outcome!r}")  # noqa: TRY004
    return ResultStore(out_dir, chunk_size=chunk_size).write(outcome.result, outcome.manifest)
