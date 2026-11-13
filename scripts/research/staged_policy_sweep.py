"""分批策略族全网格扫描（预注册 §8）。

吃 ``preds.npz``（4 键 exp_ret/true_ret/dates/codes）+ 折 test 窗，跑 §8.2 冻结网格
（16 个分批策略 + 3 个外部对照 + 1 个退化对照 = 20 行），逐日复核实际持仓峰值，
落盘 ``logs/walkforward/{fold}/staged_backtest.json``（结构与 ``backtest.json`` 对齐，
多一个 ``staged`` 段）。

为什么另立脚本而不复用 ``run_staged_window``：staged 链路只吃冻结信号 Parquet
（``trading_date/instrument_id/exp_ret/status/buy_eligible`` + 文件 SHA pin），且
``staged_allocation`` / ``staged_order_strategy`` 等 14 个文件被
``w1_prefix/prefix_attestor`` 源码 SHA pin 覆盖（故意保留的红项）。本脚本改用
``BatchedOrderStrategy`` + core 订单引擎，零改动既有语义。

折集 / 训练协议（``--fold-set`` / ``--train_protocol``）：

- ``d0``（默认）+ ``expanding``：既有 D0 八折行为，产物根 ``logs/walkforward``；
- ``v2`` + ``expanding``：v2 十折，产物根 ``logs/walkforward_v2``；
- ``v2`` + ``half_year``：v2 十折半年训练协议，**产物根**
  ``logs/walkforward_v2_halfyear_staged``（独立根，不与只读证据根混放）；
  权重根 ``logs/walkforward_v2_halfyear``、预测缓存通常在
  ``logs/walkforward_v2_halfyear_fullcalendar``（用 ``--preds`` 显式指向）。

写入前有四道保护：只读证据根（:data:`PROTECTED_OUTPUT_ROOTS` 及其任意子目录）
一律拒绝；目标 ``staged_backtest.json`` 已存在即拒绝；产物根与折集身份不符即拒绝；
D0 八折既有分批产物只在显式 ``--allow-overwrite`` 时才允许覆盖（并打印警告）。

用法：
  uv run --project . python -m scripts.research.staged_policy_sweep --fold F1
  uv run --project . python -m scripts.research.staged_policy_sweep --fold F1 --only A_N3_k3_equal
  uv run --project . python -m scripts.research.staged_policy_sweep --fold F1 --fold-set v2 \
      --train_protocol half_year --checkpoint-root logs/walkforward_v2_halfyear \
      --out-root logs/walkforward_v2_halfyear_staged \
      --preds logs/walkforward_v2_halfyear_fullcalendar/F1/preds.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.evaluation import evaluate_account

from backtest.cnn_adapter.batched_order_strategy import (
    MAX_HOLDINGS,
    BatchedOrderStrategy,
    BatchedPolicy,
    holdings_violations,
    peak_holdings,
)
from backtest.cnn_adapter.historical_costs import build_cost_resolver
from backtest.cnn_adapter.market import CnnMarketDataProvider
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON, CnnPredictionAdapter
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.engine import benchmark_index_nav, nav_metrics
from config.defaults import DEFAULT_PARQUET
from scripts.research.neighborhood_validation import (
    COMMISSION,
    INITIAL_CAPITAL,
    backtest,
    fee_kwargs,
    load_index,
    slice_window,
)
from scripts.research.protocol_identity import (
    HALF_YEAR_DIR_MARKERS,
    assert_out_root_writable,
)
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    PRIMARY_TARGET,
    PRIMARY_TOPN,
    STRATEGY_DAYS_PER_YEAR,
    annualized_from_nav,
    verify_labels_horizon,
)
from scripts.research.walkforward_folds import (
    ACCEPTANCE_FOLD_NAMES,
    TRAIN_PROTOCOLS,
    Fold,
    fold_for_protocol,
    get_fold,
)
from scripts.research.walkforward_folds_v2 import (
    ACCEPTANCE_FOLD_NAMES_V2,
    get_fold_v2_for_protocol,
)

__all__ = [
    "DEFAULT_CHECKPOINT_ROOT",
    "FOLD_SETS",
    "PROTECTED_OUTPUT_ROOTS",
    "STAGED_OUT_ROOT_HALF_YEAR_V2",
    "acceptance_fold_names",
    "assert_writable_target",
    "build_grid",
    "default_checkpoint_root",
    "default_out_root",
    "is_legacy_d0_staged_artifact",
    "protected_root_of",
    "resolve_fold",
    "run_staged_fold",
    "run_strategy",
    "summarize_fold",
    "validate_fold_set_protocol",
]

DEFAULT_INDEX_DIR_WIN = "Z:/prd/kline_index/day"
DEFAULT_INDEX_DIR_POSIX = "data/test/kline_index/day"
# 预注册 §8.2：主参数事后只读，不得因 test 数字调整。
PRIMARY_STAGED = "A_N3_k3_equal"

# 折集名（与 walkforward_train / walkforward_eval 的 --fold-set 同值）。
FOLD_SETS: tuple[str, ...] = ("d0", "v2")
# D0 八折 checkpoint / 产物根的既有默认值（不因新增折集而改变）。
DEFAULT_CHECKPOINT_ROOT = "logs/walkforward"
# 各折集 + 协议下的权重根与产物根；v2 与 D0 完全隔离，half_year 再单独一层。
DEFAULT_OUT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "d0": "logs/walkforward",
    "v2": "logs/walkforward_v2",
}
CHECKPOINT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "d0": DEFAULT_CHECKPOINT_ROOT,
    "v2": "logs/walkforward_v2",
}
HALF_YEAR_ROOT_BY_FOLD_SET: dict[str, str] = {
    "v2": "logs/walkforward_v2_halfyear",
}
# half_year 的**写产物**根：与只读权重/证据根 ``logs/walkforward_v2_halfyear`` 分离。
STAGED_OUT_ROOT_HALF_YEAR_V2 = "logs/walkforward_v2_halfyear_staged"
# 只读证据根（主仓已存在十折冻结产物）：任何层级都不得写入（含子目录）。
#
# 说明：这是**黑名单**，只覆盖当前已知的 5 个冻结证据根，**不是唯一防线**；
# ``walkforward_v2_halfyear_newexp`` 这类未来派生根不在其中。v2 + half_year 的最终
# 防线是 :data:`STAGED_OUT_ROOT_HALF_YEAR_V2` **白名单**（deny-by-default）：
# 产物根必须位于该根之内，新增实验根须显式加入白名单并补测试。
# 黑名单保留用于跨协议/跨折集防御（如 d0 或 v2+expanding 误指这些根）。
PROTECTED_OUTPUT_ROOTS: tuple[str, ...] = (
    "logs/walkforward_v2_halfyear",
    "logs/walkforward_v2_halfyear_7thr",
    "logs/walkforward_v2_halfyear_ledger",
    "logs/walkforward_v2_halfyear_taxstress",
    "logs/walkforward_v2_halfyear_boardcap3",
)
# D0 八折已有的分批产物（受保护，不允许被默认覆盖）。
D0_LEGACY_STAGED_FOLDS: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 9))


def validate_fold_set_protocol(fold_set: str, train_protocol: str) -> None:
    """折集 × 协议组合合法性（D0 折集没有半年训练方案的产物身份）。"""
    if fold_set not in FOLD_SETS:
        raise ValueError(f"未知折集 {fold_set!r}，可选 {list(FOLD_SETS)}")
    if train_protocol not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {train_protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if fold_set == "d0" and train_protocol != "expanding":
        raise ValueError(
            f"折集 d0 不支持 train_protocol={train_protocol!r}（D0 折表无该协议产物）；"
            f"半年协议请用 --fold-set v2 --train_protocol half_year")


def resolve_fold(fold_name: str, fold_set: str = "d0",
                 train_protocol: str = "expanding") -> Fold:
    """按折集 + 训练协议取折定义。

    ``d0``（默认）只走既有 ``get_fold`` + ``fold_for_protocol``，路径与改动前逐字相同；
    ``d0`` 不接受 ``half_year``（D0 折表无半年训练方案的产物身份），显式传入即 raise。
    """
    validate_fold_set_protocol(fold_set, train_protocol)
    if fold_set == "d0":
        return fold_for_protocol(get_fold(fold_name), train_protocol)
    return get_fold_v2_for_protocol(fold_name, train_protocol)


def acceptance_fold_names(fold_set: str = "d0") -> tuple[str, ...]:
    """折集对应的验收折名（summary 的 ``missing_folds`` 分母）。"""
    if fold_set not in FOLD_SETS:
        raise ValueError(f"未知折集 {fold_set!r}，可选 {list(FOLD_SETS)}")
    return ACCEPTANCE_FOLD_NAMES_V2 if fold_set == "v2" else ACCEPTANCE_FOLD_NAMES


def default_out_root(fold_set: str = "d0", train_protocol: str = "expanding") -> str:
    """折集 + 协议对应的默认**写产物**根。

    ``v2`` + ``half_year`` 使用独立根 ``logs/walkforward_v2_halfyear_staged``：
    ``logs/walkforward_v2_halfyear*`` 是只读权重/证据根（见 ``PROTECTED_OUTPUT_ROOTS``）。
    """
    if fold_set == "v2" and train_protocol == "half_year":
        return STAGED_OUT_ROOT_HALF_YEAR_V2
    return DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]


def default_checkpoint_root(fold_set: str = "d0",
                            train_protocol: str = "expanding") -> str:
    """折集 + 协议对应的默认**权重读根**（只读，不承载本脚本产物）。

    ``<root>/<fold>/run_s42/best_model.pth`` 只被读取用于谱系记录与 horizon 自证；
    half_year 的权重在 ``logs/walkforward_v2_halfyear``（与写产物根分离）。
    """
    if fold_set == "v2" and train_protocol == "half_year":
        return HALF_YEAR_ROOT_BY_FOLD_SET["v2"]
    return CHECKPOINT_ROOT_BY_FOLD_SET[fold_set]


def _same_dir(left: str | Path, right: str | Path) -> bool:
    """目录等价比较：先比字面，再尝试 ``resolve``（目录可能还不存在）。"""
    left_path, right_path = Path(left), Path(right)
    if left_path == right_path:
        return True
    try:
        return left_path.resolve() == right_path.resolve()
    except OSError:
        return False


def _comparison_key(path: str | Path) -> str:
    """跨平台比较键：``resolve`` 后统一大小写（Windows）与分隔符（``normcase``）。"""
    resolved = Path(path).resolve()
    return os.path.normcase(str(resolved))


def _is_within(path: str | Path, root: str | Path) -> bool:
    """``path`` 是否等于 ``root`` 或位于其下（按 resolve 后的祖先关系判定）。

    不使用字符串前缀比较：``logs/walkforward_v2_halfyear`` 是
    ``logs/walkforward_v2_halfyear_7thr`` 的字符串前缀，前缀判定会误伤兄弟目录。
    """
    path_key, root_key = _comparison_key(path), _comparison_key(root)
    if path_key == root_key:
        return True
    try:
        relative = os.path.relpath(path_key, root_key)
    except ValueError:  # 跨盘符（Windows）
        return False
    return relative != os.pardir and not relative.startswith(os.pardir + os.sep)


def protected_root_of(path: str | Path) -> str | None:
    """命中只读证据根（含其任意子目录）时返回该根，否则 ``None``。"""
    for root in PROTECTED_OUTPUT_ROOTS:
        if _is_within(path, root):
            return root
    return None


def _assert_not_protected_root(fold_set: str, out_root: str | Path,
                               train_protocol: str) -> None:
    """第一道：只读证据根及其任意子目录一律拒绝，v2+half_year 再叠白名单。

    顺序（先黑名单、后白名单）：

    1. **黑名单**：命中 :data:`PROTECTED_OUTPUT_ROOTS`（含任意子目录）→ raise。
       这是跨协议/跨折集防御，不因 ``--allow-overwrite`` 放开。
    2. **白名单**：``fold_set='v2' and train_protocol='half_year'`` 的产物根必须位于
       :data:`STAGED_OUT_ROOT_HALF_YEAR_V2` 之内（含相等），否则 raise ——
       deny-by-default，未来派生根（``..._newexp`` / ``..._staged2``）同样被拒。
    """
    hit = protected_root_of(out_root)
    if hit is not None:
        raise ValueError(
            f"拒绝写入：产物根 {out_root} 位于只读证据根 {hit} 之内（或其本身），"
            f"该根下的十折冻结产物不得覆盖；"
            f"请改用 {default_out_root(fold_set, train_protocol)}")
    if fold_set == "v2" and train_protocol == "half_year" and not _is_within(
            out_root, STAGED_OUT_ROOT_HALF_YEAR_V2):
        raise ValueError(
            f"拒绝写入：fold_set='v2' + train_protocol='half_year' 的产物根 "
            f"{out_root} 不在白名单根 {STAGED_OUT_ROOT_HALF_YEAR_V2} 之内；"
            f"如需新增实验根，请显式加入白名单常量并补测试")


def _looks_like_half_year_root(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return any(marker in name for marker in HALF_YEAR_DIR_MARKERS)


def _is_walkforward_d0_root(path: str | Path) -> bool:
    """是否 D0 的验收产物根 ``logs/walkforward``（既有 8 个分批产物所在）。"""
    return _same_dir(path, DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"])


def is_legacy_d0_staged_artifact(fold: str, fold_set: str = "d0",
                                 out_root: str | Path | None = None) -> bool:
    """该目标路径是否命中 D0 八折既有分批产物（受保护文件）。"""
    root = Path(out_root) if out_root is not None else Path(DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"])
    return fold_set == "d0" and _is_walkforward_d0_root(root) and fold in D0_LEGACY_STAGED_FOLDS


def _assert_fold_set_root(fold_set: str, out_root: str | Path,
                          train_protocol: str = "expanding") -> None:
    """第二道：产物根不得跨折集/协议（v2 不得写 D0 根，D0 不得写任何 v2 根）。

    先过只读证据根保护（含子目录），再复用
    :func:`protocol_identity.assert_out_root_writable` 的目录名/根级语义：
    ``expanding`` 拒绝带 half_year 标识的根；``half_year`` 拒绝折集自己的 expanding 根。
    """
    _assert_not_protected_root(fold_set, out_root, train_protocol)
    v2_roots = (DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"], STAGED_OUT_ROOT_HALF_YEAR_V2)
    if fold_set == "v2":
        if _is_walkforward_d0_root(out_root):
            raise ValueError(
                f"拒绝写入：fold_set='v2' 的产物根不得是 D0 根 {out_root}；"
                f"请改用 {default_out_root('v2', train_protocol)}")
        assert_out_root_writable(
            out_root, train_protocol,
            expanding_root=DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"])
        return
    for root in v2_roots:
        if _same_dir(out_root, root):
            raise ValueError(
                f"拒绝写入：fold_set='d0' 的产物根不得指向 v2 根 {out_root}；"
                f"D0 产物根为 {DEFAULT_OUT_ROOT_BY_FOLD_SET['d0']}")
    if _looks_like_half_year_root(out_root):
        raise ValueError(
            f"拒绝写入：fold_set='d0' 不得写入目录名含 half_year 标识的根 {out_root}")


def assert_writable_target(out_path: str | Path, *, fold: str, fold_set: str = "d0",
                           out_root: str | Path | None = None,
                           allow_overwrite: bool = False) -> None:
    """第三道：目标文件已存在时默认拒绝（含 D0 既有 8 个分批产物的额外保护）。"""
    path = Path(out_path)
    if not path.is_file():
        return
    legacy = is_legacy_d0_staged_artifact(fold, fold_set, out_root)
    if not allow_overwrite:
        suffix = "（D0 既有分批产物，受保护）" if legacy else ""
        raise ValueError(
            f"拒绝覆盖已存在的分批产物 {path}{suffix}；"
            f"确认需要重跑请显式传 --allow-overwrite")
    if legacy:
        print(f"警告：覆盖 D0 既有分批产物 {path}（--allow-overwrite 显式授权）")


def _assert_checkpoint_root(fold_set: str, train_protocol: str,
                            checkpoint_root: str | Path | None) -> str:
    """权重根身份校验。

    缺省值保持 D0 的 ``logs/walkforward``（行为零漂移）；``fold_set='v2'`` 下该缺省值
    就是错配（v2 权重不在 D0 根），必须显式改指 v2 根；half_year 必须落在 half_year 根。
    """
    resolved = (str(checkpoint_root) if checkpoint_root is not None
                else DEFAULT_CHECKPOINT_ROOT)
    if fold_set == "v2" and _is_walkforward_d0_root(resolved):
        raise ValueError(
            f"拒绝使用：fold_set='v2' 的 --checkpoint-root 不能是 D0 根 {resolved}；"
            f"请显式传 --checkpoint-root {default_checkpoint_root(fold_set, train_protocol)}")
    if fold_set == "d0" and _looks_like_half_year_root(resolved):
        raise ValueError(
            f"拒绝使用：fold_set='d0' 的 --checkpoint-root 不得指向 half_year 根 {resolved}；"
            f"D0 权重根为 {DEFAULT_CHECKPOINT_ROOT}")
    if (fold_set == "v2" and train_protocol == "expanding"
            and _looks_like_half_year_root(resolved)):
        raise ValueError(
            f"拒绝使用：fold_set='v2' + train_protocol='expanding' 的 "
            f"--checkpoint-root 不得指向 half_year 根 {resolved}；"
            f"expanding 权重根为 {CHECKPOINT_ROOT_BY_FOLD_SET['v2']}")
    if (fold_set == "v2" and train_protocol == "half_year"
            and not _looks_like_half_year_root(resolved)):
        raise ValueError(
            f"拒绝使用：fold_set='v2' + train_protocol='half_year' 的 --checkpoint-root "
            f"必须指向 half_year 根（如 {HALF_YEAR_ROOT_BY_FOLD_SET['v2']}），"
            f"实际 {resolved}")
    return resolved


def build_grid() -> tuple[BatchedPolicy, ...]:
    """§8.2 冻结网格（A 档 12 + B 档 3 + C 档 1）。"""
    rows: list[BatchedPolicy] = []
    for tranches in (2, 3):
        for interval in (1, 3):
            for weight in ("equal", "front", "back"):
                rows.append(BatchedPolicy(
                    name=f"A_N{tranches}_k{interval}_{weight}",
                    tranches=tranches, interval=interval, weight_mode=weight))
    rows.append(BatchedPolicy(name="B_continuity", tranches=3, interval=3, continuity=True))
    rows.append(BatchedPolicy(name="B_exit2", tranches=3, interval=3, exit_tranches=2))
    rows.append(BatchedPolicy(name="B_exit_rank10", tranches=3, interval=3, exit_rank=10))
    rows.append(BatchedPolicy(name="C_batch1_n1", tranches=1))
    return tuple(rows)


def _adapter(preds: dict, checkpoint: str) -> CnnPredictionAdapter:
    return CnnPredictionAdapter(
        preds, model_name="cnn_transformer",
        checkpoint=checkpoint,
        bins_version="BINS52_v1", eval_script_version="walkforward_eval@v1")


def _cost() -> CostConfig:
    """券商佣金假设（买卖万2 / 最低佣金 5）；印花税/过户费由执行日 resolver 逐笔解析。"""
    return CostConfig(
        commission_rate_buy=COMMISSION["commission_rate_buy"],
        commission_rate_sell=COMMISSION["commission_rate_sell"],
        min_commission=COMMISSION["min_commission"],
    )


def _to_dates(days: Sequence[Any]) -> tuple[date, ...]:
    """numpy datetime64 / date 混合序列统一成 calendar ``date``。

    core 的 ``ensure_calendar_date`` 显式拒绝 ``np.datetime64``（``type(x) is date`` 检查），
    而 ``slice_window`` 返回的 ``np.unique`` 结果是 datetime64。
    """
    converted = {_as_date(day) for day in days}
    return tuple(sorted(converted))


def _as_date(day: Any) -> date:
    """单个日期规整：``np.datetime64`` 走 astype(object)，``datetime`` 取 .date()。"""
    if type(day) is date:
        return day
    if isinstance(day, np.datetime64):
        return np.datetime64(day, "D").astype(object)
    if isinstance(day, datetime):
        return day.date()
    return day


def _checkpoint_path(root: str | Path, fold_name: str) -> str:
    """``<root>/<fold>/run_s42/best_model.pth``（POSIX 分隔，与既有产物字符串一致）。"""
    return (Path(root) / fold_name / "run_s42" / "best_model.pth").as_posix()


def run_strategy(preds: dict, fold_name: str, policy: BatchedPolicy, *,
                 parquet: str = DEFAULT_PARQUET,
                 days: Sequence[date] | None = None,
                 market: CnnMarketDataProvider | None = None,
                 checkpoint: str | None = None) -> dict[str, Any]:
    """单策略单折：core 订单引擎跑完整窗 + 逐日持仓复核。"""
    resolved_checkpoint = (checkpoint if checkpoint is not None
                           else _checkpoint_path(DEFAULT_CHECKPOINT_ROOT, fold_name))
    adapter = _adapter(preds, resolved_checkpoint)
    signal_days = (_to_dates(days) if days is not None
                   else tuple(adapter.available_dates))
    provider = market if market is not None else CnnMarketDataProvider(parquet)
    strategy = BatchedOrderStrategy(adapter, policy)
    cost = _cost()
    started = time.perf_counter()
    result = run_account_backtest_from_orders(
        dates=signal_days, execution_calendar=signal_days, signal_dates=signal_days,
        strategy=strategy, market=provider,
        execution_config=ExecutionConfig(final_liquidation="force"),
        portfolio_config=PortfolioConfig(top_n=policy.max_holdings, lot_size=policy.lot_size),
        cost_config=cost, cost_config_resolver=build_cost_resolver(commission=cost),
        run_id=f"staged_{fold_name}_{policy.name}",
        model_id="cnn_transformer", initial_capital=INITIAL_CAPITAL,
    )
    filled = tuple(event.amount for event in result.trades)
    evaluation = evaluate_account(result.account_snapshots, result.methodology,
                                  initial_capital=INITIAL_CAPITAL, trade_amounts=filled)
    peak = peak_holdings(result.account_snapshots)
    violations = holdings_violations(result.account_snapshots)
    return {
        "policy": policy.as_dict(),
        "annualized_return": float(evaluation.get("annualized_return", 0.0)),
        "sharpe": float(evaluation.get("sharpe", 0.0)),
        "max_drawdown": float(evaluation.get("max_drawdown", 0.0)),
        "turnover": float(evaluation.get("turnover", 0.0)),
        "peak_holdings": peak,
        "holdings_violation": bool(violations),
        "holdings_violation_dates": violations,
        "trade_count": len(result.trades),
        "counters": strategy.counters,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def _reference_peak_holdings(cache: dict, parquet: str, **kwargs: Any) -> int:
    """对照组同样从逐日快照复核峰值持仓（口径与分批族一致，不引用 target 的常数）。"""
    outcome = run_cnn_backtest(pred_cache=cache, parquet_path=parquet,
                               initial_capital=INITIAL_CAPITAL, **fee_kwargs(), **kwargs)
    return peak_holdings(outcome.result.account_snapshots)


def _assert_v2_label_mode(meta: Mapping[str, Any], npz: Path) -> None:
    """v2 折集的预测缓存必须是 ``label_mode="excess"`` 口径。

    v2 十折的训练/推理产物统一用 excess 标签（``walkforward_train --label_mode excess``
    默认）；若按 ``absolute`` 解释，``true_ret`` 与基准超额口径错位，属身份错配，
    fail-closed 而不是静默降级。
    """
    recorded = meta.get("label_mode")
    if recorded is None:
        raise ValueError(
            f"v2 折集要求预测缓存声明 label_mode='excess'，但 {npz.parent} 的 "
            f"preds_meta.json 缺该字段；请确认用的是 v2 折集的推理产物")
    if str(recorded) != "excess":
        raise ValueError(
            f"v2 折集要求 label_mode='excess'，实际 {recorded!r}（{npz.parent}）；"
            f"v2 的 true_ret 是截面超额口径，不能按其他标签模式解释")


def _horizon_status(fold: Fold, npz: Path, checkpoint: Path,
                    verify: bool, *, fold_set: str = "d0") -> dict[str, Any]:
    """确定本次使用的 horizon 自证口径（不重复跑整套 dataset 重建）。

    ``walkforward_eval`` 已把 ``label_mode`` 与 ``verified_horizon`` 写进
    ``preds_meta.json``；此处沿用该记录，只有缺失且 checkpoint 在场时才重跑自证。

    ``fold_set="v2"`` 时额外要求 ``label_mode="excess"``（身份错配即 raise）；
    ``d0`` 保持既有 ``absolute`` 缺省与不校验语义（零漂移）。
    """
    meta_path = npz.parent / "preds_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if fold_set == "v2":
        _assert_v2_label_mode(meta, npz)
    label_mode = str(meta.get("label_mode", "absolute"))
    verified = (bool(meta.get("verified"))
                and meta.get("verified_horizon") == PREDICTED_HORIZON)
    if verify and not verified:
        resolved = Path(str(meta.get("checkpoint") or checkpoint))
        if resolved.is_file():
            verify_labels_horizon(str(npz), str(resolved), fold,
                                  parquet=DEFAULT_PARQUET)
            verified = True
        else:
            print(f"[{fold.name}] 缺 checkpoint，跳过 horizon 自证（结果标 UNVERIFIED）")
    if verified:
        print(f"[{fold.name}] horizon 自证沿用 preds_meta.json"
              f"（label_mode={label_mode}, H={PREDICTED_HORIZON}）")
    return {"label_mode": label_mode, "verified": verified}


def run_staged_fold(fold_name: str, *, parquet: str = DEFAULT_PARQUET,
                    out_root: str | None = None,
                    preds_path: str | None = None, index_dir: str | None = None,
                    only: str | None = None,
                    verify_horizon: bool = True,
                    fold_set: str = "d0",
                    train_protocol: str = "expanding",
                    checkpoint_root: str | None = None,
                    allow_overwrite: bool = False) -> Path:
    """在 fold 的 test 窗跑 §8.2 全网格（含 3 个外部对照）并落盘。

    ``fold_set`` / ``train_protocol`` 决定折表、产物根与权重根；``d0``（默认）的
    行为与改动前逐字一致。写盘前过三道保护：产物根跨折集拒绝、目标已存在拒绝、
    D0 既有八折分批产物额外保护。
    """
    fold = resolve_fold(fold_name, fold_set, train_protocol)
    resolved_out_root = str(out_root) if out_root is not None else default_out_root(
        fold_set, train_protocol)
    _assert_fold_set_root(fold_set, resolved_out_root, train_protocol)
    resolved_checkpoint_root = _assert_checkpoint_root(
        fold_set, train_protocol, checkpoint_root)
    fold_dir = Path(resolved_out_root) / fold.name
    out_path = fold_dir / "staged_backtest.json"
    assert_writable_target(out_path, fold=fold.name, fold_set=fold_set,
                           out_root=resolved_out_root, allow_overwrite=allow_overwrite)
    npz = Path(preds_path) if preds_path else fold_dir / "preds.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"预测缓存不存在: {npz}（先跑 walkforward_eval 导出）")
    checkpoint = _checkpoint_path(resolved_checkpoint_root, fold.name)
    # horizon 自证缺省仍按「产物根下 run_s42」查找（D0 历史行为），显式给了
    # --checkpoint-root 才改用该根；preds_meta.json 里的 checkpoint 优先级最高。
    # 注：v2 下 checkpoint_root=None 已在上方 _assert_checkpoint_root 被拒绝，
    # 故「产物根下 run_s42 找不到权重 → UNVERIFIED」只可能出现在 D0 路径。
    legacy_checkpoint = (Path(resolved_out_root) / fold.name / "run_s42" / "best_model.pth"
                         if checkpoint_root is None else Path(checkpoint))
    horizon_status = _horizon_status(fold, npz, legacy_checkpoint, verify_horizon,
                                    fold_set=fold_set)

    from backtest.cnn_adapter.cache import load_prediction_cache

    arrays = load_prediction_cache(str(npz))
    if arrays.get("true_ret") is None:
        raise ValueError(f"{npz} 缺 true_ret（历史缓存），无法按 §8 口径评估")
    if not horizon_status["verified"]:
        print(f"[{fold.name}] 警告：horizon 未经自证，本次结果标 UNVERIFIED")
    preds = {"exp_ret": np.asarray(arrays["exp_ret"], dtype=np.float64),
             "true_ret": np.asarray(arrays["true_ret"], dtype=np.float64),
             "dates": arrays["dates"], "codes": arrays["codes"]}
    cache, days = slice_window(preds, fold.test_start, fold.test_end)
    if len(days) < 10:
        raise ValueError(f"{fold.name}: test 窗只有 {len(days)} 个交易日，无法回测")

    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    bench_nav = benchmark_index_nav(index_dates, index_close, days)
    bench_annual = annualized_from_nav(bench_nav)
    bench_annual_252 = float(nav_metrics(bench_nav)["annual"])
    print(f"\n[{fold.name}] test 窗 {fold.test_start}~{fold.test_end} ({len(days)} 天) "
          f"基准 {DEFAULT_BENCHMARK} annual={bench_annual:+.4f}"
          f"（{STRATEGY_DAYS_PER_YEAR} 天口径）")

    policies = build_grid()
    if only:
        policies = tuple(p for p in policies if p.name == only)
        if not policies:
            raise ValueError(f"--only {only!r} 不在 §8.2 网格内")
    provider = CnnMarketDataProvider(parquet)

    rows: list[dict] = []
    for policy in policies:
        row = run_strategy(preds, fold.name, policy, parquet=parquet,
                           days=days, market=provider, checkpoint=str(checkpoint))
        row["excess"] = row["annualized_return"] - bench_annual
        row["benchmark_annual"] = bench_annual
        row["staged"] = True
        rows.append(row)
        flag = "  ⇐ 持仓超限" if row["holdings_violation"] else ""
        print(f"  {policy.name:<20} annual={row['annualized_return']:+.4f} "
              f"超额={row['excess']:+.4f} peak={row['peak_holdings']:>2} "
              f"trades={row['trade_count']:>4} ({row['elapsed_seconds']}s){flag}")

    reference_rows: list[dict] = []
    for label, kwargs in (
        ("target_100_500", {"mode": "target", "target_size": PRIMARY_TARGET[0],
                            "sell_buffer": PRIMARY_TARGET[1]}),
        ("target_100_0", {"mode": "target", "target_size": PRIMARY_TARGET[0], "sell_buffer": 0}),
        ("rolling_topn10", {"mode": "rolling", "top_n": PRIMARY_TOPN}),
    ):
        metrics = backtest(cache, parquet, **kwargs)
        annual = float(metrics.get("annualized_return", 0.0))
        # 对照组的持仓峰值必须实测而非默认值，否则 §8.4 第 11 条并列报告不成立。
        reference_rows.append({
            "name": label, **{k: v for k, v in kwargs.items()},
            "annualized_return": annual,
            "sharpe": float(metrics.get("sharpe", 0.0)),
            "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
            "turnover": float(metrics.get("turnover", 0.0)),
            "benchmark_annual": bench_annual,
            "excess": annual - bench_annual,
            "peak_holdings": _reference_peak_holdings(cache, parquet, **kwargs),
            "holdings_violation": None,
            "staged": False,
        })
        row = reference_rows[-1]
        row["holdings_violation"] = bool(row["peak_holdings"] > MAX_HOLDINGS)
        print(f"  {label:<20} annual={annual:+.4f} 超额={row['excess']:+.4f} "
              f"peak={row['peak_holdings']}")

    payload = {
        "fold": fold.as_dict(),
        "preds": str(npz),
        "horizon_verification": horizon_status,
        "test_days": int(len(days)),
        "benchmark": {"index": DEFAULT_BENCHMARK, "annual": bench_annual,
                      "annual_252_basis": bench_annual_252,
                      "days_per_year": STRATEGY_DAYS_PER_YEAR, "nav_points": int(len(bench_nav))},
        "prereg": {"section": "docs/research/walkforward_prereg_20261101.md §8",
                   "primary": PRIMARY_STAGED, "max_holdings": MAX_HOLDINGS},
        "staged": {"grid": rows, "reference": reference_rows},
        "primary": _primary_entry(rows, reference_rows),
        "criteria": _fold_criteria(rows, reference_rows, bench_annual),
    }
    if fold_set != "d0" or train_protocol != "expanding":
        # 非 D0 默认身份才落折集/协议字段，保证 D0 产物结构与改动前逐字一致。
        payload["fold_set"] = fold_set
        payload["train_protocol"] = train_protocol
        payload["checkpoint_root"] = str(resolved_checkpoint_root)
    # 写盘前再验一次（本次运行期间目标可能已被别的进程写入）。
    assert_writable_target(out_path, fold=fold.name, fold_set=fold_set,
                           out_root=resolved_out_root, allow_overwrite=allow_overwrite)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold.name}] 分批结果已保存: {out_path}")
    return out_path


def _primary_entry(rows: list[dict], reference_rows: list[dict]) -> dict[str, Any]:
    found = next((row for row in rows if row["policy"]["name"] == PRIMARY_STAGED), None)
    return {"staged": found, "reference": reference_rows}


def _fold_criteria(rows: list[dict], reference_rows: list[dict],
                   bench_annual: float) -> dict[str, Any]:
    """§5.1 三条 + §8.4 第 11–12 条（逐策略逐折）。"""
    def judge(row: dict) -> dict[str, bool]:
        annual = float(row["annualized_return"])
        excess = annual - bench_annual
        peak = int(row.get("peak_holdings", MAX_HOLDINGS))
        return {"c1_return_nonneg": annual >= 0.0, "c2_excess_positive": excess > 0.0,
                "c3_holdings_le_10": peak <= MAX_HOLDINGS and not row.get("holdings_violation", False)}

    per_policy = {}
    for row in rows:
        checks = judge(row)
        per_policy[row["policy"]["name"]] = {**checks, "pass": all(checks.values())}
    per_reference = {}
    for row in reference_rows:
        checks = judge(row)
        per_reference[row["name"]] = {**checks, "pass": all(checks.values())}
    return {"per_policy": per_policy, "per_reference": per_reference,
            "c11_reference_reported": bool(reference_rows),
            "c12_strict_return_gate": "任何折 annualized_return < 0 即 FAIL，不因 excess>0 放宽"}


def summarize_fold(payloads: dict[str, dict]) -> dict[str, Any]:
    """§8.4 第 13 条：主参数一阶邻域（N2k3equal / N3k1equal）逐折符号与极差。

    邻域行缺失时该折标 ``complete=False`` 并按「未满足」计入，不因缺行自证通过。
    """
    primary = PRIMARY_STAGED
    neighbors = ("A_N2_k3_equal", "A_N3_k1_equal")
    per_fold: dict[str, Any] = {}
    for fold_name, payload in payloads.items():
        rows = {row["policy"]["name"]: row for row in payload["staged"]["grid"]}
        primary_row = rows.get(primary)
        if primary_row is None:
            continue
        neighbor_rows = [rows[name] for name in neighbors if name in rows]
        complete = len(neighbor_rows) == len(neighbors)
        excesses = [primary_row["excess"]] + [row["excess"] for row in neighbor_rows]
        per_fold[fold_name] = {
            "complete": complete,
            "primary_excess": primary_row["excess"],
            "neighbor_excess": {row["policy"]["name"]: row["excess"] for row in neighbor_rows},
            "all_same_sign": complete and (
                all(value > 0.0 for value in excesses) or all(value <= 0.0 for value in excesses)),
            "excess_range": float(max(excesses) - min(excesses)) if complete else float("nan"),
        }
    return {
        "primary": primary, "neighbors": list(neighbors), "per_fold": per_fold,
        "c13_all_folds_same_sign": bool(per_fold) and all(
            v["all_same_sign"] for v in per_fold.values()),
        "c13_max_excess_range": max(
            (v["excess_range"] for v in per_fold.values() if v["complete"]),
            default=float("nan")),
        "c13_incomplete_folds": [name for name, v in per_fold.items() if not v["complete"]],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="分批策略族全网格扫描（预注册 §8）")
    p.add_argument("--fold", default=None, help="折名，如 F1（--summary 时可省略）")
    p.add_argument("--summary", action="store_true", help="汇总全部折的 §8.4 第 13 条")
    p.add_argument("--parquet", default=DEFAULT_PARQUET)
    p.add_argument("--out-root", default=None,
                   help="产物根；缺省按折集/协议取 d0=logs/walkforward、"
                        "v2=logs/walkforward_v2、"
                        "v2+half_year=logs/walkforward_v2_halfyear_staged")
    p.add_argument("--preds", default=None)
    p.add_argument("--index-dir", default=None)
    p.add_argument("--only", default=None, help="只跑一个策略名（调试用）")
    p.add_argument("--no-verify-horizon", action="store_true")
    p.add_argument("--fold-set", choices=list(FOLD_SETS), default="d0",
                   help="折集：d0（默认，D0 八折）/ v2（十折）")
    p.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                   help="训练窗协议：expanding（默认）/ half_year（仅 --fold-set v2）")
    p.add_argument("--checkpoint-root", default=None,
                   help="权重根（<root>/<fold>/run_s42/best_model.pth）；缺省为 "
                        "logs/walkforward（D0 历史行为），fold_set=v2 时必须显式指向 "
                        "logs/walkforward_v2 或 logs/walkforward_v2_halfyear")
    p.add_argument("--allow-overwrite", action="store_true",
                   help="允许覆盖已存在的 staged_backtest.json（含 D0 既有八折分批产物）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.fold_set == "d0" and args.train_protocol != "expanding":
        raise SystemExit(
            f"--fold-set d0 不支持 --train_protocol {args.train_protocol}；"
            f"半年协议只能用 --fold-set v2 --train_protocol half_year")
    if args.summary:
        return _print_summary(args.out_root, fold_set=args.fold_set,
                              train_protocol=args.train_protocol)
    if not args.fold:
        raise SystemExit("需要 --fold（或 --summary）")
    run_staged_fold(args.fold, parquet=args.parquet, out_root=args.out_root,
                    preds_path=args.preds, index_dir=args.index_dir, only=args.only,
                    verify_horizon=not args.no_verify_horizon,
                    fold_set=args.fold_set, train_protocol=args.train_protocol,
                    checkpoint_root=args.checkpoint_root,
                    allow_overwrite=args.allow_overwrite)
    return 0


def _print_summary(out_root: str | None, *, fold_set: str = "d0",
                   train_protocol: str = "expanding") -> int:
    """只汇总已完成折；缺折如实列出，不插值也不宣布通过。"""
    fold_names = acceptance_fold_names(fold_set)
    root = Path(out_root) if out_root is not None else Path(
        default_out_root(fold_set, train_protocol))
    payloads: dict[str, dict] = {}
    for name in fold_names:
        path = root / name / "staged_backtest.json"
        if path.is_file():
            payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    if not payloads:
        raise FileNotFoundError(f"{root} 下没有任何验收折 staged_backtest.json")
    summary = summarize_fold(payloads)
    if fold_set != "d0" or train_protocol != "expanding":
        # 同 payload 口径：D0 默认身份的 summary 结构保持与改动前一致。
        summary["fold_set"] = fold_set
        summary["train_protocol"] = train_protocol
    summary["folds_present"] = list(payloads)
    summary["missing_folds"] = [name for name in fold_names if name not in payloads]
    (root / "staged_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tag = "" if (fold_set == "d0" and train_protocol == "expanding") else (
        f"；fold_set={fold_set}, train_protocol={train_protocol}")
    print(f"\n§8.4 第 13 条（主参数 {summary['primary']} 邻域 {summary['neighbors']}{tag}）")
    for fold_name, item in sorted(summary["per_fold"].items()):
        print(f"  {fold_name}: 主={item['primary_excess']:+.4f} 邻域={item['neighbor_excess']} "
              f"同号={item['all_same_sign']} 极差={item['excess_range']:.4f}")
    print(f"  全折同号={summary['c13_all_folds_same_sign']} "
          f"最大极差={summary['c13_max_excess_range']:.4f}")
    if summary["missing_folds"]:
        print(f"  缺折（不参与结论）: {summary['missing_folds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
