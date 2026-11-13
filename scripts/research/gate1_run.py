"""第一门（退化逐日逐笔复现）驱动：A 臂（v2 主档）vs B 臂（tranches=1 退化新策略）。

口径（冻结 note E 第 1 门）：同折、同 preds、同执行上下文，逐日 NAV 逐位一致 +
逐笔成交（instrument/side/shares/price/fee）一致 + 逐日候选集等价 + 逐日退出判定等价。

本脚本只做编排与落盘，不实现策略、不实现判据：

- A 臂：``run_cnn_backtest(mode="target", target_size=100, sell_buffer=500)``，
  与 ``walkforward_eval._run_fold_backtest`` 同一条默认构造路径（**未改策略行为**）；
- B 臂：``strategy_factory`` 注入 ``BatchedOrdersStrategy``，政策
  ``tranches=1, exit_tranches=1, entry_band=10, exit_rank=600, max_holdings=10``；
- 两臂唯一差异是策略来源；执行上下文（preds / 日历 / 公司行动 / 费用 resolver /
  ``price_basis`` / ``ExecutionConfig`` / ``ExitOnlyStrategy``）逐项相同；
- 证据：每臂落 ``ledger.jsonl``（逐日意图 + 成交身份）、``trades_raw.jsonl``
  （TradeEvent 全字段）、``result/``（ResultStore 三件套，供层 2 自检）。

为什么 A 臂不调 ``walkforward_eval.backtest_fold``：那会跑完整 18 点网格并写
``logs/walkforward_v2*``。本脚本只跑主参数单点，产物落 ``logs/gate1``，并用冻结
``backtest.json`` 的 ``primary.target`` 逐项核对 A 臂数值。

``--dry-run`` 只解析参数、检查输入存在与资源门，**不加载 preds / 不建执行上下文**。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from backtest.cnn_adapter.batched_v2 import BatchedOrdersStrategy, BatchedPolicyV2
from backtest.cnn_adapter.execution_ledger import compare_trade_events
from backtest.cnn_adapter.runner import (
    StrategyBuildResult,
    run_cnn_backtest,
    write_cnn_result,
)
from scripts.research.gate1_compare import (
    band_equivalence,
    compare_intents,
    compare_nav,
    compare_orders,
    compare_trades,
    load_intent_rows,
    load_jsonl,
    load_nav_rows,
    occupied_codes_at_decision,
)

__all__ = ["main"]

PRIMARY_TARGET_SIZE = 100
PRIMARY_SELL_BUFFER = 500
PRIMARY_ENTRY_BAND = 10
PRIMARY_EXIT_RANK = PRIMARY_TARGET_SIZE + PRIMARY_SELL_BUFFER
INITIAL_CAPITAL = 1_000_000.0

# 资源门（审定稿 §D）：回测是 CPU/内存任务，GPU 空闲不是充分条件。
MIN_FREE_GB = 4.0
# 内存必须连续多次采样取最小值：训练进程的可用内存是爬坡的，单次采样会假通过。
MEMORY_SAMPLES = 3
MEMORY_SAMPLE_INTERVAL_SECONDS = 5.0


# ---------------------------------------------------------------------------
# 资源门
# ---------------------------------------------------------------------------

def _free_memory_gb() -> float:
    """可用物理内存（GB）的单次读数；**无法判定时返回 ``nan``**（表示未知，不是无限）。

    返回 ``nan`` 而不是 ``inf``：``inf`` 会被 ``inf >= 4.0`` 判成满足，把「探测失败」
    悄悄变成「内存充足」。未知必须由调用方显式判为不通过（fail-closed）。
    探测失败包括：``psutil`` 缺失、系统调用异常、取值非有限。
    """
    try:
        import psutil
    except ImportError:  # pragma: no cover - 环境已装 psutil
        return float("nan")
    try:
        available = float(psutil.virtual_memory().available)
    except (OSError, ValueError, TypeError):  # pragma: no cover - 平台异常
        return float("nan")
    return available / (1024 ** 3)


def _sample_free_memory(*, samples: int = MEMORY_SAMPLES,
                        interval_seconds: float = MEMORY_SAMPLE_INTERVAL_SECONDS,
                        reader: Callable[[], float] | None = None,
                        sleeper: Callable[[float], None] | None = None) -> dict[str, Any]:
    """连续采样可用内存并取**最小值**，同时判定这组读数是否「有效」。

    为什么不能单次采样：训练进程的可用内存是爬坡的（实测 5.00 → 4.05 → 3.61 → 3.23 GiB，
    间隔 5 秒），单次采样可能撞在坡顶之上而误判为充足。

    **这只降低「瞬时误判」的概率，不构成并发保护**：3 次 × 5 秒只约束过去约 10 秒，
    无法阻止第 11 秒外部队列启动下一次训练，也无法覆盖「进程已创建但尚未占用 GPU/内存」
    的窗口。真实重跑必须由主会话统一排定重任务专用时段，不能靠本采样自行判定可以抢资源。

    「有效」的唯一口径：``samples >= MEMORY_SAMPLES`` 且**每一次读数都是有限值**。
    任一读数非有限（``nan``/``inf``/取值失败）即 ``valid=False``，调用方必须 fail-closed
    拒绝启动；非有限读数原样保留在 ``readings_gb``，位置记入 ``non_finite_indices``，
    不得静默丢弃后仍判通过。

    ``reader``/``sleeper`` 只供单测注入，生产路径用默认实现。
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError(f"samples must be a positive int, got {samples!r}")
    if interval_seconds < 0:
        raise ValueError(f"interval_seconds must be >= 0, got {interval_seconds!r}")
    read = reader if reader is not None else _free_memory_gb
    wait = sleeper if sleeper is not None else time.sleep
    readings: list[float] = []
    for index in range(samples):
        if index:
            wait(float(interval_seconds))
        readings.append(float(read()))

    non_finite_indices = [index for index, value in enumerate(readings)
                          if not math.isfinite(value)]
    all_finite = not non_finite_indices
    enough_samples = samples >= MEMORY_SAMPLES
    minimum = min(readings) if readings and all_finite else None
    return {
        "readings_gb": readings,
        "minimum_gb": minimum,
        "samples": samples,
        "interval_seconds": float(interval_seconds),
        "non_finite_indices": non_finite_indices,
        "all_readings_finite": all_finite,
        "enough_samples": enough_samples,
        "valid": bool(all_finite and enough_samples),
    }


def _gpu_state() -> dict[str, Any]:
    """GPU 快照：区分「桌面合成器的常态占用」与「真的有人在算」。

    为什么不能只看 ``utilization_pct > 0``：本机桌面合成器/浏览器常驻，采样恒为 1–3%，
    按「非零即忙」判定会让资源门永远无法通过（那等于把门禁写死成拒绝）。
    因此 ``idle`` 的定义是**没有计算进程持有 GPU 上下文**，证据取
    ``nvidia-smi --query-compute-apps`` 的进程名；利用率与显存只作诊断字段。

    探测失败（``nvidia-smi`` 缺失/报错/输出无法解析）返回 ``available=False`` 且
    ``status="unknown"``——**未知不等于空闲**，由 ``_resource_snapshot`` 判为不通过。
    """
    import subprocess

    compute_markers = ("python", "nvcc", "nsys", "ncu")
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        apps_done = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "status": "unknown", "reason": f"nvidia-smi unavailable: {exc}"}
    if completed.returncode != 0:
        return {"available": False, "status": "unknown",
                "reason": (completed.stderr or "").strip() or "nvidia-smi failed"}
    gpus = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        gpus.append({"index": int(parts[0]), "memory_used_mib": int(parts[1]),
                     "memory_total_mib": int(parts[2]), "utilization_pct": int(parts[3])})
    if not gpus:
        # 输出无法解析：不能当作「没有 GPU 在算」
        return {"available": False, "status": "unknown", "reason": "nvidia-smi output unparsable"}
    compute_apps: list[dict[str, Any]] = []
    if apps_done.returncode == 0:
        for line in apps_done.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 2:
                continue
            compute_apps.append({"pid": parts[0], "process_name": parts[1]})
    compute_busy = [app for app in compute_apps
                    if any(marker in app["process_name"].lower() for marker in compute_markers)]
    return {"available": True, "status": "known", "gpus": gpus, "compute_apps": compute_apps,
            "compute_busy": compute_busy, "idle": not compute_busy}


def _self_and_ancestors() -> set[int]:
    """本进程 + 全部祖先进程的 PID。

    为什么需要祖先链：``.venv\\Scripts\\python.exe`` 是启动器，真实解释器是它的子进程；
    只排除 ``os.getpid()`` 会让启动器自己被当成「并发回测」，把门禁变成永久拒绝。
    """
    try:
        import psutil
    except ImportError:  # pragma: no cover
        return {os.getpid()}
    pids = {os.getpid()}
    try:
        for ancestor in psutil.Process(os.getpid()).parents():
            pids.add(int(ancestor.pid))
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        pass
    return pids


def _backtest_competitors(*, exclude_pids: Sequence[int] = ()) -> list[dict[str, Any]]:
    """列出其它正在跑的回测/推理进程（判「无其他 parquet 重读进程」）.

    检索口径按命令行关键字，覆盖本项目全部回测入口（``walkforward_eval`` /
    ``walkforward_continuous`` / ``gate1_run`` / ``run_backtest``）。只读枚举，
    不 kill、不改变任何进程优先级。

    为什么用 ``psutil`` 而不是嵌套 ``powershell -Command``：经 ``python -c`` 再套
    一层 PowerShell 时引号转义极易失效并**静默返回空列表**——那会把资源门写成
    永远通过。``psutil`` 直接枚举，取不到命令行时显式计入 ``unreadable``，不假装空闲。
    """
    try:
        import psutil
    except ImportError:  # pragma: no cover - 环境已装 psutil
        return [{"pid": 0, "command": "psutil unavailable", "unreadable": True}]
    # 只匹配「模块/脚本入口」形态，避免把 `python -c '...gate1_run...'` 这类内联探针
    # 误判成并发回测（那会让门禁自己把自己挡住）。
    markers = ("-m scripts.research.walkforward_eval",
               "-m scripts.research.walkforward_continuous",
               "-m scripts.research.gate1_run",
               "scripts/research/walkforward_eval.py",
               "scripts/run_backtest.py")
    excluded = {int(pid) for pid in exclude_pids} | _self_and_ancestors()
    found: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []
    for process in psutil.process_iter(["pid", "name"]):
        try:
            pid = int(process.info["pid"])
            if pid in excluded:
                continue
            name = str(process.info.get("name") or "").lower()
            if "python" not in name:
                continue
            command = " ".join(process.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        if not command:
            unreadable.append({"pid": pid, "command": "", "unreadable": True})
            continue
        if any(marker in command for marker in markers):
            found.append({"pid": pid, "command": command})
    return [*found, *unreadable]


def _resource_snapshot(*, exclude_pids: Sequence[int] = ()) -> dict[str, Any]:
    """资源门快照；``satisfied`` 为 False 时真实运行必须中止（**fail-closed**）。

    门禁三条件（审定稿 §D）：可用内存 ≥ 4GB、GPU 空闲、**无其他 parquet 重读进程**。

    「未知」一律按不满足处理：
    - 内存：任一次读数非有限，或采样次数不足 → ``memory_status="unknown"``；
    - GPU：``nvidia-smi`` 不可用/输出无法解析 → ``gpu_status="unknown"``；
    - 进程枚举：``psutil`` 不可用 → 计入 ``unreadable`` → 视为存在并发。
    只有**实证**满足才算满足，不存在「无法判定就放行」的路径。

    第三条不是 GPU 空闲的替代，而是并列条件：别的回测正在惰性读 raw parquet 时，
    本进程的耗时与内存峰值都不再可归因，两臂的可比性也会被外部负载扰动。
    """
    memory = _sample_free_memory()
    gpu = _gpu_state()
    competitors = _backtest_competitors(exclude_pids=exclude_pids)

    memory_valid = bool(memory["valid"])
    free_gb = memory["minimum_gb"] if memory_valid else None
    memory_ok = bool(memory_valid and free_gb is not None and free_gb >= MIN_FREE_GB)
    memory_status = "unknown" if not memory_valid else ("ok" if memory_ok else "insufficient")

    gpu_known = bool(gpu.get("available")) and gpu.get("status") == "known"
    gpu_status = "known" if gpu_known else "unknown"
    gpu_ok = bool(gpu_known and gpu.get("idle"))

    no_competitor_ok = not competitors

    return {
        "free_memory_gb": free_gb,
        "free_memory_readings_gb": memory["readings_gb"],
        "free_memory_minimum_gb": free_gb,
        "free_memory_samples": memory["samples"],
        "free_memory_interval_seconds": memory["interval_seconds"],
        "free_memory_non_finite_indices": memory["non_finite_indices"],
        "free_memory_all_readings_finite": memory["all_readings_finite"],
        "minimum_free_memory_gb": MIN_FREE_GB,
        "memory_status": memory_status,
        "memory_ok": memory_ok,
        "gpu": gpu,
        "gpu_status": gpu_status,
        "gpu_ok": gpu_ok,
        "concurrent_backtests": competitors,
        "no_competitor_ok": no_competitor_ok,
        "satisfied": bool(memory_ok and gpu_ok and no_competitor_ok),
    }


def _skip_gate_decision(snapshot: Mapping[str, Any], *, skip: bool) -> dict[str, Any]:
    """``--skip-resource-gate`` 的唯一允许豁免面：**并发回测**。

    默认禁止；只有在「内存与 GPU 两条本身已实证满足、唯独存在并发回测」时才放行。
    其余一律拒绝，且**未知也拒绝**（fail-closed）：

    - ``rejected_memory_unknown``：内存探测失败/读数非有限/采样不足；
    - ``rejected_memory_below_minimum``：实证最小值 < 4GB；
    - ``rejected_gpu_unknown``：``nvidia-smi`` 不可用或输出无法解析；
    - ``rejected_gpu_compute_busy``：GPU 上有计算进程。

    返回 ``allowed``（是否可启动）、``skip_reason``、当时的 ``free_memory_gb`` 实测值
    以及各条件状态，供 ``plan.json`` / ``verdict.json`` 留证。
    """
    memory_status = str(snapshot.get("memory_status") or "unknown")
    gpu_status = str(snapshot.get("gpu_status") or "unknown")
    memory_ok = bool(snapshot.get("memory_ok"))
    gpu_ok = bool(snapshot.get("gpu_ok"))
    competitor_ok = bool(snapshot.get("no_competitor_ok"))
    resource_ok = bool(snapshot.get("satisfied"))
    decision: dict[str, Any] = {
        "skip_requested": bool(skip),
        "allowed": resource_ok,
        "skip_reason": None,
        "free_memory_gb": snapshot.get("free_memory_gb"),
        "free_memory_readings_gb": snapshot.get("free_memory_readings_gb"),
        "minimum_free_memory_gb": MIN_FREE_GB,
        "memory_status": memory_status,
        "memory_ok": memory_ok,
        "gpu_status": gpu_status,
        "gpu_ok": gpu_ok,
        "no_competitor_ok": competitor_ok,
    }
    if resource_ok:
        return decision
    # 未知优先：无法判定就是不可启动，不允许「跳过」把它变成可以
    if memory_status == "unknown":
        decision["skip_reason"] = "rejected_memory_unknown"
        return decision
    if not memory_ok:
        decision["skip_reason"] = "rejected_memory_below_minimum"
        return decision
    if gpu_status == "unknown":
        decision["skip_reason"] = "rejected_gpu_unknown"
        return decision
    if not gpu_ok:
        decision["skip_reason"] = "rejected_gpu_compute_busy"
        return decision
    if not skip:
        decision["skip_reason"] = "rejected_competitor_without_skip"
        return decision
    if not competitor_ok:
        decision["allowed"] = True
        decision["skip_reason"] = "competitor_only"
    return decision


# ---------------------------------------------------------------------------
# 臂
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArmSpec:
    """一条臂：除 ``factory`` 外两臂构造参数逐项相同。"""

    name: str
    factory: Any | None = None


class _DelegateObserver:
    """把 ``ExecutionUpdate`` 转给策略实例；策略在工厂里构造，晚于本 observer 创建.

    runner 的次序是「先调 ``strategy_factory``、后 ``_assemble_observer``」，所以
    首个回调发生时 ``strategy`` 必然已就绪；未就绪即显式失败，不静默丢事件。
    """

    def __init__(self) -> None:
        self.strategy: Any | None = None

    def on_update(self, update) -> None:
        if self.strategy is None:
            raise RuntimeError("strategy not built before first observer callback")
        self.strategy.on_update(update)


def _batched_factory(delegate: _DelegateObserver, *, entry_band: int = PRIMARY_ENTRY_BAND,
                     exit_rank: int = PRIMARY_EXIT_RANK,
                     portfolio_top_n: int = PRIMARY_TARGET_SIZE) -> Any:
    """B 臂工厂：``tranches=1 / exit_tranches=1`` 退化配置（冻结 note B.3）。

    ``entry_band``/``exit_rank`` 默认取冻结值（10/600）；测试夹具用更小规模的口径传入。
    """
    policy = BatchedPolicyV2(
        name="gate1_degenerate",
        tranches=1,
        interval=3,
        weight_mode="equal",
        entry_band=entry_band,
        exit_rank=exit_rank,
        exit_tranches=1,
        exit_interval=3,
        max_holdings=10,
        cash_reserve=0.0,
        lot_size=100,
    )

    def factory(request):
        strategy = BatchedOrdersStrategy(request.adapter, policy, occupancy=request.occupancy)
        delegate.strategy = strategy
        # portfolio_top_n 只影响 core PortfolioConfig.top_n（默认路径为 target_size）；
        # 本政策持仓上限由 max_holdings 自行约束，这里显式对齐基线避免口径漂移。
        return StrategyBuildResult(strategy=strategy, portfolio_top_n=portfolio_top_n)

    factory.policy = policy
    return factory


def _nav_rows(snapshots: Sequence[Any], *, start_exclusive: date,
              end_inclusive: date) -> list[dict[str, Any]]:
    """主段逐日 NAV（与 runner 主段切法一致：锚点日不计入）。"""
    rows: list[dict[str, Any]] = []
    for snapshot in snapshots:
        if not (start_exclusive < snapshot.date <= end_inclusive):
            continue
        rows.append({
            "date": snapshot.date.isoformat(),
            "nav": float(snapshot.nav),
            "cash": float(snapshot.cash),
            "available_cash": (None if snapshot.available_cash is None
                               else float(snapshot.available_cash)),
            "positions": {code: int(position.shares)
                          for code, position in sorted(snapshot.positions.items())
                          if position.shares > 0},
        })
    return rows


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def _write_nav(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _order_rows(outcome: Any) -> list[dict[str, Any]]:
    """``OrderResult`` → 逐单证据行（含买入 ``cash_amount`` 的位模式）。

    为什么单独落：``trades.parquet`` 只有成交事件，丢失被拒/零手订单的预算；
    预算漂移（例如同日多单现金竞争的浮点缩放）可能不改变股数却改变 ``cash_amount``，
    只比成交无法发现。这里保存 ``cash_amount``/``shares`` 的 IEEE-754 位模式。
    """
    rows: list[dict[str, Any]] = []
    for result in outcome.result.order_results:
        order = result.order
        cash_amount = order.cash_amount
        rows.append({
            "instrument_id": order.instrument_id,
            "side": order.side.value,
            "order_id": order.order_id,
            "cash_amount": None if cash_amount is None else float(cash_amount),
            "cash_amount_bits": None if cash_amount is None else struct.pack(">d", float(cash_amount)).hex(),
            "requested_shares": None if order.shares is None else int(order.shares),
            "filled_shares": int(result.filled_shares),
            "status": result.status.value,
            "reason": None if result.reason is None else str(result.reason),
            "fees": float(result.fees),
            "fill_price": None if result.fill_price is None else float(result.fill_price),
        })
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def _run_arm(*, arm: ArmSpec, common: Mapping[str, Any], out_dir: Path,
             start_exclusive: date, end_inclusive: date, outcome_capture=None) -> dict[str, Any]:
    """跑一条臂：落 nav / ledger / trades_raw / result 三件套 / run.json。"""
    arm_dir = out_dir / arm.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = arm_dir / "ledger.jsonl"
    raw_trades_path = arm_dir / "trades_raw.jsonl"
    kwargs = dict(common)
    extra_observers: list[Any] = []
    delegate: _DelegateObserver | None = None
    built_factory: Any | None = None
    if arm.factory is not None:
        delegate = _DelegateObserver()
        # ``arm.factory`` 是构造器，``.policy`` 在它返回的工厂对象上（不是构造器本身）
        built_factory = arm.factory(delegate)
        kwargs["strategy_factory"] = built_factory
        extra_observers.append(delegate)
    if extra_observers:
        kwargs["extra_observers"] = extra_observers

    outcome = run_cnn_backtest(ledger_path=ledger_path, raw_trades_path=raw_trades_path, **kwargs)
    result_dir = write_cnn_result(outcome, arm_dir / "result")

    nav_rows = _nav_rows(outcome.result.account_snapshots, start_exclusive=start_exclusive,
                         end_inclusive=end_inclusive)
    _write_nav(arm_dir / "nav.jsonl", nav_rows)
    order_rows = _order_rows(outcome)
    _write_jsonl(arm_dir / "orders.jsonl", order_rows)
    policy_counters = None
    if delegate is not None and delegate.strategy is not None:
        strategy = delegate.strategy
        policy_counters = {
            "strategy_counters": dict(strategy.counters),
            "episode_book": {
                "order_seq": int(strategy.book.order_seq),
                "episode_cycle": dict(strategy.book.episode_cycle),
                "open_episodes": list(strategy.book.codes),
                "seen_order_ids": len(strategy.book.seen_order_ids),
                "seen_episode_ids": len(strategy.book.seen_episode_ids),
            },
        }
    payload = {
        "arm": arm.name,
        "strategy_factory": "batched_degenerate" if arm.factory is not None else None,
        "policy": (None if built_factory is None
                   else built_factory.policy.as_dict()),
        "policy_counters": policy_counters,
        "config_hash": outcome.config_hash,
        "data_fingerprint": outcome.data_fingerprint,
        "account_evaluation": dict(outcome.account_evaluation),
        "n_snapshots": len(outcome.result.account_snapshots),
        "n_nav_days": len(nav_rows),
        "n_trades": len(outcome.result.trades),
        "n_raw_rows": len(outcome.result.trades),
        "ledger_path": str(ledger_path),
        "raw_trades_path": str(raw_trades_path),
        "result_dir": str(result_dir),
    }
    if outcome_capture is not None:
        outcome_capture(outcome, payload, arm_dir)
    _write_json(arm_dir / "run.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 比对
# ---------------------------------------------------------------------------

def _fee_totals(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """按侧汇总 ``commission`` / ``stamp_tax`` / ``transfer_fee``（15 字段之一部分）."""
    totals: dict[str, dict[str, float]] = {}
    for record in records:
        side = str(record.get("side"))
        bucket = totals.setdefault(side, {"commission": 0.0, "stamp_tax": 0.0,
                                          "transfer_fee": 0.0, "amount": 0.0, "shares": 0.0})
        bucket["commission"] += float(record.get("commission") or 0.0)
        bucket["stamp_tax"] += float(record.get("stamp_tax") or 0.0)
        bucket["transfer_fee"] += float(record.get("transfer_fee") or 0.0)
        bucket["amount"] += float(record.get("amount") or 0.0)
        bucket["shares"] += float(record.get("shares") or 0.0)
    return {side: {key: round(value, 10) for key, value in bucket.items()}
            for side, bucket in sorted(totals.items())}


def _compare(out_dir: Path, *, arm_a: str, arm_b: str,
             ranking: Any | None = None, days: Sequence[str] = ()) -> dict[str, Any]:
    """两臂比对：逐日 NAV 位模式 / 逐笔成交多重集 / 逐日意图 / B.2 候选集等价。"""
    a_dir, b_dir = out_dir / arm_a, out_dir / arm_b
    nav_a = load_nav_rows(a_dir / "nav.jsonl")
    nav_b = load_nav_rows(b_dir / "nav.jsonl")
    nav_result = compare_nav(nav_a, nav_b, label=f"{arm_a}_vs_{arm_b}")

    # 层 2 自检：每臂 trades_raw ↔ 自己的 trades.parquet（验证旁路采集无损）。
    self_check: dict[str, Any] = {}
    for name, folder in ((arm_a, a_dir), (arm_b, b_dir)):
        outcome = compare_trade_events(folder / "trades_raw.jsonl", folder / "result")
        self_check[name] = {"ok": outcome.ok, "raw_count": outcome.raw_count,
                            "parquet_count": outcome.parquet_count,
                            "raw_only": outcome.raw_only,
                            "parquet_only": outcome.parquet_only,
                            "errors": list(outcome.errors[:20])}

    # 跨臂：A 的原始事件 ↔ B 的 ResultStore（同一 15 字段多重集，含重复计数）。
    trades_result = compare_trades(left_raw=a_dir / "trades_raw.jsonl",
                                   right_parquet=b_dir / "result",
                                   label=f"{arm_a}_vs_{arm_b}")
    intents_a = load_intent_rows(a_dir / "ledger.jsonl")
    intents_b = load_intent_rows(b_dir / "ledger.jsonl")
    intent_result = compare_intents(intents_a, intents_b, label=f"{arm_a}_vs_{arm_b}")

    from backtest.cnn_adapter.execution_ledger import load_raw_trades

    fees = {arm_a: _fee_totals(load_raw_trades(a_dir / "trades_raw.jsonl")),
            arm_b: _fee_totals(load_raw_trades(b_dir / "trades_raw.jsonl"))}
    # B.2 运行期断言（不是只靠推导）：用 ledger 的权威 post_state 重建逐日占用集，
    # 再断言「前 entry_band 名截断到 slots」与「前 100 名截断到 slots」逐日相同。
    orders_result = compare_orders(
        load_jsonl(a_dir / "orders.jsonl"), load_jsonl(b_dir / "orders.jsonl"),
        label=f"{arm_a}_vs_{arm_b}")
    expected_days = tuple(str(day) for day in days)
    band_result: dict[str, Any] | None = None
    band_error: str | None = None
    if ranking is None:
        band_error = "ranking_unavailable"
    elif not expected_days:
        band_error = "empty_required_days"
    else:
        band_result = band_equivalence(
            occupied=occupied_codes_at_decision(a_dir / "ledger.jsonl"),
            ranking=ranking, entry_band=PRIMARY_ENTRY_BAND,
            max_holdings=10, required_days=expected_days)
    # B.2 必须是「完整覆盖且全部一致」才通过。``None``（未产出）与
    # ``status != "pass"``（缺证据/有差异）都判整体 FAIL——否则真实运行
    # 会在「没检查」或「只检查了部分日子」时静默 PASS。
    band_ok = bool(
        band_result is not None
        and band_result.get("status") == "pass"
        and band_result.get("n_days_checked") == len(expected_days)
        and band_result.get("n_days_required") == len(expected_days)
    )
    payload = {
        "nav": nav_result,
        "trades": trades_result,
        "intents": intent_result,
        "band_equivalence": band_result,
        "band_expected_days": len(expected_days),
        "band_error": band_error,
        "layer2_self_check": self_check,
        "fee_totals": fees,
        # 诊断（不计入门禁）：冻结第一门的判据是 NAV / 成交 / 候选集 / 退出判定，
        # 不包含「买入现金预算位模式」。这里单列预算差异，供 B.3 #4/#5（预算与同日
        # 现金竞争）归因使用；若股数因此改变，会先在 trades/intents 上报 FAIL。
        "orders_diagnostic": orders_result,
        "ok": bool(nav_result["ok"] and trades_result["ok"] and intent_result["ok"]
                   and all(item["ok"] for item in self_check.values())
                   and band_ok),
    }
    _write_json(out_dir / "comparison.json", payload)
    return payload


def _ranking_closure(cache: Mapping[str, Any]) -> Any:
    """按日返回全截面名次（exp_ret 降序、并列按代码升序），供 B.2 断言使用。

    排序键与 ``CnnTargetOrderStrategy._ranked_predictions`` / ``BatchedOrdersStrategy._ranks``
    完全一致：``(-value, instrument_id)``。
    """
    import numpy as np

    dates = np.asarray(cache["dates"]).astype("datetime64[D]")
    codes = np.asarray(cache["codes"])
    values = np.asarray(cache["exp_ret"], dtype=np.float64)
    by_day: dict[str, list[tuple[str, float]]] = {}
    for day, code, value in zip(dates, codes, values, strict=True):
        code_str = str(code)
        if not np.isfinite(value):
            continue
        by_day.setdefault(str(day), []).append((code_str, float(value)))
    cache_map: dict[str, tuple[str, ...]] = {}

    def ranking(day: str) -> tuple[str, ...]:
        cached = cache_map.get(day)
        if cached is not None:
            return cached
        ordered = tuple(code for code, _ in sorted(by_day.get(day, ()),
                                                   key=lambda item: (-item[1], item[0])))
        cache_map[day] = ordered
        return ordered

    return ranking


def _baseline_check(out_dir: Path, *, arm_a: str, frozen_backtest: Path | None) -> dict[str, Any] | None:
    """A 臂数值 ↔ 冻结 ``backtest.json`` 的 ``primary.target``（同参数单点核对）。"""
    if frozen_backtest is None:
        return None
    if not frozen_backtest.is_file():
        return {"ok": False, "error": f"missing frozen backtest: {frozen_backtest}"}
    frozen = json.loads(frozen_backtest.read_text(encoding="utf-8"))
    primary = dict(frozen["primary"]["target"])
    run = json.loads((out_dir / arm_a / "run.json").read_text(encoding="utf-8"))
    evaluation = dict(run["account_evaluation"])
    fields = {
        "total_return": (float(evaluation.get("total_return", float("nan"))),
                         float(primary.get("total_return", float("nan")))),
        "annualized_return": (float(evaluation.get("annualized_return", float("nan"))),
                              float(primary.get("annualized_return_engine", float("nan")))),
    }
    mismatch = {name: {"arm_a": left, "frozen": right}
                for name, (left, right) in fields.items() if left != right}
    return {"ok": not mismatch, "frozen_path": str(frozen_backtest),
            "frozen_threshold": primary.get("threshold"),
            "frozen_periods": primary.get("periods"),
            "fields": {name: {"arm_a": left, "frozen": right}
                       for name, (left, right) in fields.items()},
            "mismatch": mismatch}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="第一门：tranches=1 退化策略 vs v2 主档 逐日逐笔复现比对")
    parser.add_argument("--fold", default="F10", help="v2 折名（默认 F10）")
    parser.add_argument("--preds", required=True,
                        help="完整日历 preds.npz（v2 产物，勿用 D0 标签耦合 preds）")
    parser.add_argument("--out-root", required=True, help="产物根（必须落在 logs/gate1 下）")
    parser.add_argument("--frozen-backtest", default=None,
                        help="冻结 backtest.json（缺省自动取主仓库 v2 core013 产物）")
    parser.add_argument("--parquet", default=None,
                        help="train parquet（缺省用 config.defaults.DEFAULT_PARQUET）")
    parser.add_argument("--raw-market-dir", default="Z:/dev/kline/day")
    parser.add_argument("--status-db", default="Z:/dev/quant_data_dev.db")
    parser.add_argument("--index-dir", default="Z:/prd/kline_index/day")
    parser.add_argument("--st-policy", default="roster")
    parser.add_argument("--fee-mode", default="historical", choices=("historical", "static"))
    parser.add_argument("--dry-run", action="store_true",
                        help="只校验参数/输入/资源门，不加载 preds、不建执行上下文")
    parser.add_argument("--skip-resource-gate", action="store_true",
                        help="仅在「并发回测」一条上豁免资源门；内存不足或 GPU 有计算进程时仍拒绝")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_root = Path(args.out_root)
    gate_ok = "logs/gate1" in out_root.as_posix().lower()
    if not gate_ok:
        raise SystemExit(f"--out-root 必须落在 logs/gate1 下，got {out_root}")
    preds = Path(args.preds)
    frozen = Path(args.frozen_backtest) if args.frozen_backtest else None
    checks = {
        "preds_exists": preds.is_file(),
        "raw_market_dir_exists": Path(args.raw_market_dir).is_dir(),
        "status_db_exists": Path(args.status_db).is_file(),
        "index_dir_exists": Path(args.index_dir).is_dir(),
        "frozen_backtest_exists": None if frozen is None else frozen.is_file(),
    }
    resource = _resource_snapshot()
    gate_decision = _skip_gate_decision(resource, skip=args.skip_resource_gate)
    plan = {
        "fold": args.fold,
        "preds": str(preds),
        "out_root": str(out_root),
        "frozen_backtest": None if frozen is None else str(frozen),
        "primary": {"target_size": PRIMARY_TARGET_SIZE,
                    "sell_buffer": PRIMARY_SELL_BUFFER,
                    "threshold": PRIMARY_EXIT_RANK},
        "arm_b_policy": {
            "name": "gate1_degenerate", "tranches": 1, "exit_tranches": 1,
            "interval": 3, "exit_interval": 3, "weight_mode": "equal",
            "entry_band": PRIMARY_ENTRY_BAND, "exit_rank": PRIMARY_EXIT_RANK,
            "max_holdings": 10, "cash_reserve": 0.0, "lot_size": 100,
        },
        "entry_band_alignment": (
            "band=10 与 v2 候选集等价：前提为 strong_buy_threshold=0 / min_edge=0 / "
            "buy_eligible_lookup=None / rank_universe_lookup=None，且占用集定义一致"
            "（冻结 note B.2；退化为 tranches=1 时只发首腿，取前 10 名未占用者的前 "
            "slots 个，与 v2 前 100 名截断到 slots 的集合相同）"),
        "inputs": checks,
        "resource_gate": resource,
        "resource_gate_decision": gate_decision,
        "resource_gate_satisfied": bool(gate_decision["allowed"]),
        "dry_run": bool(args.dry_run),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    _write_json(out_root / "plan.json", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not all(value for value in checks.values() if value is not None):
        print("[gate1] 输入缺失，拒绝继续", file=sys.stderr)
        return 2
    if args.dry_run:
        print("[gate1] dry-run 结束：未加载 preds、未建执行上下文、未跑回测")
        return 0 if plan["resource_gate_satisfied"] else 3
    if not plan["resource_gate_satisfied"]:
        reason = gate_decision["skip_reason"]
        print(f"[gate1] 资源门不满足，拒绝启动真实重跑：reason={reason} "
              f"free_memory_gb={gate_decision['free_memory_gb']} "
              f"(minimum={MIN_FREE_GB}) memory_status={gate_decision['memory_status']} "
              f"gpu_status={gate_decision['gpu_status']} gpu_ok={gate_decision['gpu_ok']} "
              f"no_competitor_ok={gate_decision['no_competitor_ok']}", file=sys.stderr)
        if reason == "rejected_memory_unknown":
            print("[gate1] 内存探测失败/读数非有限：未知按不通过处理（--skip-resource-gate 无效）",
                  file=sys.stderr)
        elif reason == "rejected_memory_below_minimum":
            print("[gate1] --skip-resource-gate 不豁免内存条件（审定稿 §D）", file=sys.stderr)
        elif reason == "rejected_gpu_unknown":
            print("[gate1] GPU 探测不可用：未知按不通过处理（无放行开关）", file=sys.stderr)
        elif reason == "rejected_gpu_compute_busy":
            print("[gate1] --skip-resource-gate 不豁免 GPU 计算占用", file=sys.stderr)
        return 3

    # ---- 真实运行（仅在资源门满足或被显式跳过时到达） ----
    from config.defaults import DEFAULT_PARQUET
    from scripts.research.neighborhood_validation import fee_kwargs, load_index, slice_window
    from scripts.research.walkforward_eval import build_fold_execution_context
    from scripts.research.walkforward_folds_v2 import get_fold_v2
    from scripts.run_backtest import load_preds

    fold = get_fold_v2(args.fold)
    preds_cache = load_preds(str(preds))
    cache, days = slice_window(preds_cache, fold.test_start, fold.test_end)
    if len(days) < 10:
        raise SystemExit(f"{fold.name}: test 窗只有 {len(days)} 个交易日")
    index_dates, _index_close = load_index(args.index_dir, "000300.SH")
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=args.raw_market_dir, status_db=args.status_db,
        st_policy=args.st_policy, corporate_actions=True,
    )
    execution_days = tuple(context.calendar)
    common: dict[str, Any] = {
        "pred_cache": cache,
        "parquet_path": args.parquet or DEFAULT_PARQUET,
        "mode": "target",
        "target_size": PRIMARY_TARGET_SIZE,
        "sell_buffer": PRIMARY_SELL_BUFFER,
        "initial_capital": INITIAL_CAPITAL,
        "execution_calendar": execution_days,
        "evaluation_end": context.evaluation_end,
        "raw_market_path": args.raw_market_dir,
        "verified_execution_states": context.states,
        "corporate_action_provider": context.actions,
        "execution_config": context.execution_config,
        "period_id": context.period_id,
        **fee_kwargs(args.fee_mode),
    }
    arms = (ArmSpec(name="A_baseline_v2"),
            ArmSpec(name="B_degenerate_tranches1", factory=_batched_factory))
    run_payload: dict[str, Any] = {}
    for arm in arms:
        print(f"[gate1] 运行 {arm.name} ...", flush=True)
        run_payload[arm.name] = _run_arm(
            arm=arm, common=common, out_dir=out_root,
            start_exclusive=execution_days[0],
            end_inclusive=context.evaluation_end,
        )
        print(f"[gate1] {arm.name}: annual={run_payload[arm.name]['account_evaluation'].get('annualized_return')!r} "
              f"trades={run_payload[arm.name]['n_trades']}", flush=True)

    # 退化臂身份自证：B 臂必须真的注入了 BatchedOrdersStrategy，否则两臂都在跑基线，
    # 比对会「自证相同」——这是空转 PASS。任何一项不成立即 pass 无效。
    arm_identity = {
        "A_factory_is_none": run_payload["A_baseline_v2"]["strategy_factory"] is None,
        "B_factory_is_batched": run_payload["B_degenerate_tranches1"]["strategy_factory"]
        == "batched_degenerate",
        "B_policy_present": run_payload["B_degenerate_tranches1"]["policy"] is not None,
        "B_counters_present": run_payload["B_degenerate_tranches1"]["policy_counters"] is not None,
    }
    arm_identity_ok = all(arm_identity.values())
    if not arm_identity_ok:
        print(f"[gate1] 退化臂身份校验失败，PASS 无效：{arm_identity}", file=sys.stderr, flush=True)

    comparison = _compare(out_root, arm_a="A_baseline_v2", arm_b="B_degenerate_tranches1",
                          ranking=_ranking_closure(cache),
                          days=tuple(str(day) for day in days))
    baseline = _baseline_check(out_root, arm_a="A_baseline_v2", frozen_backtest=frozen)
    payload = {
        "fold": fold.as_dict(),
        "arms": {name: {"config_hash": item["config_hash"],
                        "n_trades": item["n_trades"],
                        "n_nav_days": item["n_nav_days"]} for name, item in run_payload.items()},
        "comparison": comparison,
        "baseline_check": baseline,
        "resource_gate": resource,
        "skip_resource_gate": bool(args.skip_resource_gate),
        "skip_reason": gate_decision["skip_reason"],
        "skip_free_memory_gb": gate_decision["free_memory_gb"],
        "resource_gate_decision": gate_decision,
        "arm_identity": arm_identity,
        "arm_identity_ok": arm_identity_ok,
        # 三条硬性前置，缺一不可：比对一致、基线可复现、**B 臂确实是退化策略**。
        # 少了第三条，两臂同跑基线也会「一致」，那是空转 PASS。
        "verdict": ("PASS"
                    if comparison["ok"] and arm_identity_ok
                    and (baseline is None or baseline["ok"])
                    else "FAIL"),
    }
    _write_json(out_root / "verdict.json", payload)
    print(json.dumps({"verdict": payload["verdict"], "comparison_ok": comparison["ok"],
                      "baseline_ok": None if baseline is None else baseline["ok"],
                      "arm_identity_ok": arm_identity_ok},
                     ensure_ascii=False, indent=2))
    return 0 if payload["verdict"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
