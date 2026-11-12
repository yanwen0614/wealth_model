"""v2 协议全流程编排（cap 选择 → 10 折训练 → 完整日历推理 → 10 折回测 → 连续账户 → 判据汇总）。

本模块只做**编排与断点续跑**，不复制任何训练/推理/回测/判据逻辑：

- 训练：``scripts.research.walkforward_train``（``--fold-set v2``）；
- 完整日历推理：``scripts.research.walkforward_fullcalendar``（``--fold-set v2``）；
- 单折回测与判据：``scripts.research.walkforward_eval``（``--fold-set v2``）；
- 连续账户：``scripts.research.walkforward_continuous``。

协议口径见 ``docs/research/walkforward_prereg_v2_20261109.md``（下称「预注册」）。
产物一律落在 ``logs/walkforward_v2*``；本模块**禁止**写 ``logs/walkforward_d0*``。

``select-cap`` 的信息边界（预注册 §4.2–§4.4）：**全局选参只用 F1 的 val RankIC**
（F1 val 严格早于最早 test）；F10 只提供 ``n_train`` 与单 epoch 耗时，用于算力与样本量
可行性诊断，其 val 就是 F9 test，**不参与全局选参**。实现上加三道闸：
1. 读取前用 ``_guard_read_path`` 拒绝任何落在 ``logs/walkforward_v2_fullcalendar*``
   之下的路径；
2. 记录本次 select-cap 实际读取的路径清单，事后复查（``read_paths`` 字段）；
3. 结束前自检预注册文本仍含「F1 val RankIC 最高」「F10」「不参与全局选参」，
   防止文档与代码再次漂移。

串行约束（本机 16GB 内存瓶颈）：``train`` 一次只跑一折，启动前可用内存低于阈值时等待。

口径要点：
- ``backtest`` 主口径**默认不开** ``--st-filter``；``--with-st-filter`` 的结果写
  ``logs/walkforward_v2_fullcalendar_bt_stfilter``（显式 ``--out-root`` 时自动追加
  ``_stfilter`` 后缀），两套口径永不混放。
- ``summary`` 是**硬门禁**：预注册 §5.1/§5.2 的 #7/#8/#9 只在显式阈值网格
  （590…610，band=5）上成立，因此 10 折邻域产物缺一即拒绝出判定，**不**回退到
  18 点 target×buffer 网格（那会重新引入 D0 语义混杂缺陷）。
- ``#10`` 因果性由固定 4 个 unittest 模块承载：``summary --causality-verified`` 会
  **实际运行**它们并记录结果，任一失败即拒绝置位。
- 连续账户复用 ``walkforward_continuous``（``--fold-set v2``）：``fold_slices`` 标签、
  ``fold_names`` 与 ``benchmark_declared_span`` 均为 v2 折表口径（F1..F10 /
  2020-10-09~2025-09-30），产物落 ``logs/walkforward_v2*``。

用法：
  uv run --project . python -m scripts.research.v2_pipeline status
  uv run --project . python -m scripts.research.v2_pipeline select-cap
  uv run --project . python -m scripts.research.v2_pipeline train --cap 250 --dry-run
  uv run --project . python -m scripts.research.v2_pipeline infer --dry-run
  uv run --project . python -m scripts.research.v2_pipeline backtest --dry-run
  uv run --project . python -m scripts.research.v2_pipeline continuous --dry-run
  uv run --project . python -m scripts.research.v2_pipeline neighborhood --dry-run
  uv run --project . python -m scripts.research.v2_pipeline summary
  uv run --project . python -m scripts.research.v2_pipeline all --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.research import run_fingerprint as rf
from scripts.research.protocol_identity import (
    assert_continuous_artifact_protocol,
    assert_fold_artifact_protocol,
    assert_out_root_writable,
    assert_preds_meta_protocol,
    assert_protocol_matches_run_identity,
)
from scripts.research.walkforward_folds import TRAIN_PROTOCOLS
from scripts.research.walkforward_folds_v2 import (
    COVERAGE_END_V2,
    COVERAGE_START_V2,
    FOLD_NAMES_V2,
    MIN_PASS_FOLDS_V2,
    folds_v2_for_protocol,
    validate_folds_v2_for_protocol,
)

__all__ = [
    "CAUSALITY_EVIDENCE_MODULES",
    "CAP_BUDGET_HOURS",
    "CAP_EPOCH_BUDGET",
    "CAP_MAX_EPOCHS_UPPER_BOUND",
    "CommandError",
    "SOURCE_FINGERPRINT_FILES",
    "TestIsolationError",
    "available_memory_gb",
    "backtest_root",
    "collect_causality_evidence",
    "declared_trading_window",
    "load_index_trading_days",
    "run_all",
    "run_backtest",
    "run_continuous",
    "run_infer",
    "run_neighborhood",
    "run_summary",
    "run_train",
    "run_unittest_module",
    "select_cap",
    "stage_status",
    "wait_for_memory",
]

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CAP_PROBE_ROOT = REPO_ROOT / "logs" / "cap_probe"
DEFAULT_WINDOW_COUNTS_DIR = REPO_ROOT / "logs"
DEFAULT_CAP_SELECTION = REPO_ROOT / "logs" / "v2_cap_selection.json"
DEFAULT_TRAIN_ROOT = REPO_ROOT / "logs" / "walkforward_v2"
DEFAULT_FULLCALENDAR_ROOT = REPO_ROOT / "logs" / "walkforward_v2_fullcalendar"
DEFAULT_BT_ROOT = REPO_ROOT / "logs" / "walkforward_v2_fullcalendar_bt"
DEFAULT_BT_STFILTER_ROOT = REPO_ROOT / "logs" / "walkforward_v2_fullcalendar_bt_stfilter"
DEFAULT_CONTINUOUS_ROOT = REPO_ROOT / "logs" / "walkforward_v2_continuous_fullcalendar"
DEFAULT_NEIGHBORHOOD_ROOT = REPO_ROOT / "logs" / "walkforward_v2_neighborhood"

# 半年协议下的 v2 全流程产物根：与 expanding 的 ``walkforward_v2*`` 目录完全隔离，
# 绝不覆写既有产物。``expanding`` 时一律使用上面的原默认值（行为零漂移）。
HALF_YEAR_ROOTS: dict[str, Path] = {
    "train": REPO_ROOT / "logs" / "walkforward_v2_halfyear",
    "infer": REPO_ROOT / "logs" / "walkforward_v2_halfyear_fullcalendar",
    "backtest": REPO_ROOT / "logs" / "walkforward_v2_halfyear_fullcalendar_bt",
    "backtest_stfilter":
        REPO_ROOT / "logs" / "walkforward_v2_halfyear_fullcalendar_bt_stfilter",
    "continuous": REPO_ROOT / "logs" / "walkforward_v2_halfyear_continuous_fullcalendar",
    "neighborhood": REPO_ROOT / "logs" / "walkforward_v2_halfyear_neighborhood",
}


def resolve_roots(train_protocol: str = "expanding", *,
                  train_root: Path | None = None,
                  infer_root: Path | None = None,
                  bt_root: Path | None = None,
                  continuous_root: Path | None = None,
                  neighborhood_root: Path | None = None) -> dict[str, Path]:
    """按训练协议解析各阶段产物根：显式值优先，否则 expanding 用原默认、half_year 用隔离目录。"""
    if train_protocol not in TRAIN_PROTOCOLS:
        raise ValueError(
            f"未知训练协议 {train_protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    defaults = {
        "train": DEFAULT_TRAIN_ROOT,
        "infer": DEFAULT_FULLCALENDAR_ROOT,
        "backtest": DEFAULT_BT_ROOT,
        "continuous": DEFAULT_CONTINUOUS_ROOT,
        "neighborhood": DEFAULT_NEIGHBORHOOD_ROOT,
    }
    explicit = {
        "train": train_root,
        "infer": infer_root,
        "backtest": bt_root,
        "continuous": continuous_root,
        "neighborhood": neighborhood_root,
    }
    resolved: dict[str, Path] = {}
    for key, default in defaults.items():
        if explicit[key] is not None:
            resolved[key] = Path(explicit[key])
        elif train_protocol == "half_year":
            resolved[key] = HALF_YEAR_ROOTS[key]
        else:
            resolved[key] = default
        # 写路径身份保护：显式 out-root 不再无条件放行。请求协议与目标目录身份
        # 必须一致（half_year 不得写进该折集的默认 expanding 根，反之亦然）。
        assert_out_root_writable(resolved[key], train_protocol,
                                 expanding_root=default)
    return resolved


def _resolve_protocol(protocol: str | None) -> str:
    """协议缺省回落 expanding（与既有调用点/测试的默认行为一致）。"""
    return "expanding" if protocol is None else str(protocol)


def _optional_path(value: str | Path | None) -> Path | None:
    """CLI 可选路径：``None`` 原样返回，交给协议默认解析。"""
    return None if value is None else Path(value)

# cap 候选档（预注册 §4.1）；标签同时用于 cap_probe 目录名 ``<fold>_cap<label>``。
CAP_CANDIDATES: tuple[tuple[int | None, str], ...] = ((250, "250"), (500, "500"), (None, "None"))
# 预注册 §4.3 的两种用途必须分开：
# - F1（最短训练窗）：唯一可用于**全局 cap 选择**的折，val 严格早于最早 test；
# - F10（最长训练窗）：仅用于算力/样本量可行性诊断，val = F9 test，不参与选参。
PRIMARY_FOLD_FOR_CAP = "F1"
DIAGNOSTIC_FOLD_FOR_CAP = "F10"
# cap_probe 需要读取的全部折（F1 选参 + F10 诊断）。
PROBE_FOLDS: tuple[str, ...] = (PRIMARY_FOLD_FOR_CAP, DIAGNOSTIC_FOLD_FOR_CAP)
# 预注册 §4.4/§4.6：外推总耗时上限（小时）。超过即判 over_budget。
CAP_BUDGET_HOURS = 24.0
# 预注册 §4.4/§4.6：外推所用 epoch 预算。依据实测早停 best_epoch 集中在 1–12。
CAP_EPOCH_BUDGET = 10
# 理论上界：训练脚本 max_epochs 默认 50，仅用于披露，不参与判不可行。
CAP_MAX_EPOCHS_UPPER_BOUND = 50

# 历史命名别名：保持既有调用点与测试可读性，值必须与上面三个冻结常量逐值一致。
DEFAULT_BUDGET_HOURS = CAP_BUDGET_HOURS
DEFAULT_EPOCH_BUDGET = CAP_EPOCH_BUDGET
MAX_EPOCHS_UPPER_BOUND = CAP_MAX_EPOCHS_UPPER_BOUND
# 无 training.log 可测时的单 epoch 耗时兜底（秒）；仅用于「成本暂定」展示，
# 不能作为预注册 §4.4 要求的实测依据，因此带兜底值的档不参与选定。
FALLBACK_EPOCH_SECONDS: dict[int | None, float] = {250: 132.0, 500: 150.0, None: 280.0}
# 成本证据等级（预注册 §4.4 只接受 F10 实测耗时）。
_COST_EVIDENCE_LABEL: dict[str, str] = {
    "measured_only": "F10 实测耗时",
    "mixed_with_fallback": "部分端点用兜底估计",
    "unavailable": "无可用耗时",
}
# 排除原因（必须区分「证据不足」与「算力不可行」，二者不得混写）。
EXCLUDED_INSUFFICIENT_EVIDENCE = "insufficient_evidence"
EXCLUDED_OVER_BUDGET = "over_budget"
_EXCLUDED_REASON_LABEL: dict[str, str] = {
    EXCLUDED_INSUFFICIENT_EVIDENCE:
        "证据不足（F1 选参缺失，或 F10 的 n_train / 单 epoch 耗时未实测，非算力排除）",
    EXCLUDED_OVER_BUDGET: "超出预算（外推 10 折总耗时 > 预算）",
}
# 预注册一致性自检锚点（预注册 §4.2–§4.5）：缺任一即说明文档与代码漂移。
PREREG_REQUIRED_PHRASES: tuple[str, ...] = (
    "F1 val RankIC 最高",
    "F10",
    "不参与全局选参",
)
# 预注册 §4.6 冻结的可行性门槛参数：文本必须逐值声明，代码常量必须与之一致。
CAP_PREREG_ANCHORS: tuple[str, ...] = ("24 小时", "10")
# §4.6 小节标题：确保门槛声明落在版本化小节，而不是散落在 §4.4 正文。
CAP_PREREG_SECTION = "### 4.6 可行性门槛的版本化参数"

# cap 并列时的优先级：None > 500 > 250（预注册 §4.4 第 4 条）。
_CAP_RANK: dict[int | None, int] = {250: 1, 500: 2, None: 3}

# 预注册 §7.1 因果性的固定证据清单（4 个 unittest 模块；#10 只能由它们承载）。
CAUSALITY_EVIDENCE_MODULES: tuple[str, ...] = (
    "tests.unit.data.test_identity",
    "tests.unit.data.test_causality_truncation",
    "tests.unit.scripts.test_walkforward_signals",
    "tests.unit.data.test_transform_kernel",
)
# verdict.json 的源文件指纹清单：单 git_head 无法重建，必须逐文件锁定。
# 与 ``run_fingerprint.SOURCE_FILES`` 同源，避免两份清单漂移。
SOURCE_FINGERPRINT_FILES: tuple[str, ...] = rf.SOURCE_FILES
PREREG_PATH = REPO_ROOT / "docs" / "research" / "walkforward_prereg_v2_20261109.md"

# select-cap 读取隔离：任何落在该前缀下的目录名都视为 test 窗产物。
FORBIDDEN_READ_PREFIXES: tuple[str, ...] = ("walkforward_v2_fullcalendar",)

_EPOCH_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+\s+\[INFO\]\s+epoch\s+(\d+)/")
_TEST_SUMMARY_LINE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


class CommandError(RuntimeError):
    """子进程返回非零退出码。"""


class TestIsolationError(RuntimeError):
    """select-cap 试图读取 test 窗产物（预注册 §4.2 明令禁止）。"""


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    _assert_not_d0(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _assert_not_d0(path: str | Path) -> None:
    """写保护：复用 ``run_fingerprint.assert_writable`` 的同一份冻结前缀清单。

    保持抛 ``ValueError`` 的历史契约（调用点与既有测试约定），异常文本沿用
    ``FrozenPathWriteError`` 的说明。
    """
    try:
        rf.assert_writable(path)
    except rf.FrozenPathWriteError as exc:
        raise ValueError(str(exc)) from exc


def _guard_read_path(path: str | Path) -> Path:
    """select-cap 专用读路径闸：命中 test 窗产物前缀即 raise。"""
    resolved = Path(path).resolve()
    for part in resolved.parts:
        if any(part.startswith(prefix) for prefix in FORBIDDEN_READ_PREFIXES):
            raise TestIsolationError(
                f"select-cap 禁止读取 test 窗产物（预注册 §4.2）：{resolved}")
    return resolved


def _read_json_guarded(path: Path, read_log: list[str]) -> dict[str, Any]:
    resolved = _guard_read_path(path)
    read_log.append(str(resolved))
    return json.loads(resolved.read_text(encoding="utf-8"))


def _git_head() -> str | None:
    """当前 git HEAD；不可用时返回 None（只作辅助定位，指纹以逐文件 sha256 为准）。"""
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                              capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def _sha256_file(path: Path) -> str | None:
    """文件 sha256；不存在返回 None（缺失必须显式暴露，不能静默省略）。"""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprints() -> dict[str, dict[str, Any]]:
    """``verdict.json`` 的源文件指纹：单 git_head 不足以重建，必须逐文件锁定。"""
    fingerprints: dict[str, dict[str, Any]] = {}
    for relative in SOURCE_FINGERPRINT_FILES:
        path = REPO_ROOT / relative
        fingerprints[relative] = {
            "sha256": _sha256_file(path),
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    return fingerprints


def _write_stage_fingerprint(out_dir: Path, stage: str, **context: Any) -> Path:
    """阶段开始时落 ``source_fingerprint.json``（dry-run 不写盘）。

    代码基线恒为仓库根（``REPO_ROOT``），与阶段产物目录无关；``context`` 记录
    stage / cap / seed / fold 等本次跑批参数。
    """
    _assert_not_d0(out_dir)
    extra = {"stage": stage, **context}
    path = rf.write_fingerprint(out_dir, extra=extra, root=REPO_ROOT)
    print(f"[fingerprint] {stage} 源码指纹已写入 {path}", flush=True)
    return path


def available_memory_gb() -> float:
    """当前可用物理内存（GB）；无法判定时返回 inf（不阻塞）。"""
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.ullAvailPhys) / (1024 ** 3)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return float(pages * page_size) / (1024 ** 3)
    except (AttributeError, ValueError, OSError):
        return float("inf")


def wait_for_memory(min_free_gb: float, *, poll_seconds: float = 60.0,
                    timeout_seconds: float = 6 * 3600.0) -> float:
    """可用内存低于阈值时轮询等待；超时 raise（不静默继续）。"""
    waited = 0.0
    while True:
        free_gb = available_memory_gb()
        if free_gb >= min_free_gb:
            return free_gb
        if waited >= timeout_seconds:
            raise RuntimeError(
                f"等待可用内存超时：当前 {free_gb:.2f}GB < 阈值 {min_free_gb:.2f}GB")
        print(f"[memory] 可用 {free_gb:.2f}GB < {min_free_gb:.2f}GB，"
              f"{poll_seconds:.0f}s 后重试", flush=True)
        time.sleep(poll_seconds)
        waited += poll_seconds


def run_command(cmd: list[str | Path], *, dry_run: bool = False,
                cwd: Path | None = None) -> int:
    """执行子进程；dry-run 只打印命令。任何非零退出码都 raise。"""
    rendered = [str(item) for item in cmd]
    if dry_run:
        print(f"[dry-run] {' '.join(rendered)}", flush=True)
        return 0
    print(f"[run] {' '.join(rendered)}", flush=True)
    proc = subprocess.run(rendered, cwd=str(cwd or REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise CommandError(f"命令失败 rc={proc.returncode}: {' '.join(rendered)}")
    return proc.returncode


def _resolve_folds(folds: list[str] | None) -> list[str]:
    if not folds:
        return list(FOLD_NAMES_V2)
    unknown = [name for name in folds if name.upper() not in FOLD_NAMES_V2]
    if unknown:
        raise ValueError(f"未知折名 {unknown}，可选 {list(FOLD_NAMES_V2)}")
    return [name.upper() for name in folds]


def _check_protocol(protocol: str) -> str:
    """校验协议并断言该协议下的 v2 折表自洽（折名集合 + 窗口）。"""
    resolved = _resolve_protocol(protocol)
    if resolved not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {resolved!r}，可选 {list(TRAIN_PROTOCOLS)}")
    validate_folds_v2_for_protocol(folds_v2_for_protocol(resolved), protocol=resolved)
    return resolved


def _cap_label(cap: int | None) -> str:
    return "None" if cap is None else str(cap)


def _cap_cli_value(cap: int | None) -> str:
    return "0" if cap is None else str(int(cap))


def _parse_cap(value: str | int | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("none", "null", "0", "0.0"):
        return None
    cap = int(text)
    if cap <= 0:
        return None
    return cap


def _best_metrics(run_dir: Path) -> dict[str, Any] | None:
    """读 ``epoch_metrics.json`` 的 best_epoch / best val RankIC（不存在返回 None）。"""
    path = run_dir / "epoch_metrics.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    best_epoch = payload.get("best_epoch")
    best_rank_ic: float | None = None
    for record in payload.get("history") or []:
        if record.get("epoch") == best_epoch:
            value = record.get("val_rank_ic")
            best_rank_ic = float(value) if value is not None else None
            break
    if best_rank_ic is None and payload.get("metric") == "rank_ic":
        score = payload.get("best_score")
        best_rank_ic = float(score) if score is not None else None
    return {
        "best_epoch": best_epoch,
        "best_val_rank_ic": best_rank_ic,
        "epochs_run": payload.get("epochs_run"),
        "metric": payload.get("metric"),
    }


def _measured_epoch_seconds(log_path: Path) -> float | None:
    """从 training.log 的 epoch 行时间戳估计单 epoch 墙钟（相邻 epoch 间隔中位数）。"""
    if not log_path.is_file():
        return None
    stamps: list[float] = []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        match = _EPOCH_LINE.match(line)
        if not match:
            continue
        try:
            parsed = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        stamps.append(parsed.timestamp())
    if len(stamps) < 2:
        return None
    diffs = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
    diffs = [value for value in diffs if value > 0]
    if not diffs:
        return None
    diffs.sort()
    return float(diffs[len(diffs) // 2])


# --------------------------------------------------------------------------- #
# select-cap
# --------------------------------------------------------------------------- #
def _load_window_counts(counts_dir: Path, cap: int | None, read_log: list[str]) -> dict[str, int] | None:
    name = "none" if cap is None else str(cap)
    path = counts_dir / f"v2_cap_probe_{name}.json"
    if not path.is_file():
        return None
    payload = _read_json_guarded(path, read_log)
    folds = payload.get("folds") or {}
    counts: dict[str, int] = {}
    for fold_name, row in folds.items():
        value = row.get("windows_after_downsample")
        if value is not None:
            counts[str(fold_name)] = int(value)
    return counts or None


def _estimate_total_hours(window_counts: dict[str, int] | None,
                          per_window_seconds: float | None,
                          epoch_budget: int) -> float | None:
    if not window_counts or per_window_seconds is None:
        return None
    total_windows = sum(window_counts.values())
    return total_windows * float(per_window_seconds) * int(epoch_budget) / 3600.0


def select_cap(*, cap_probe_root: Path = DEFAULT_CAP_PROBE_ROOT,
               window_counts_dir: Path = DEFAULT_WINDOW_COUNTS_DIR,
               seed: int = 42,
               epoch_budget: int = DEFAULT_EPOCH_BUDGET,
               budget_hours: float = DEFAULT_BUDGET_HOURS,
               epoch_seconds_override: dict[int | None, float] | None = None,
               selection_path: Path | None = DEFAULT_CAP_SELECTION,
               prereg_path: Path | None = PREREG_PATH,
               dry_run: bool = False) -> dict[str, Any]:
    """按预注册 §4.4 选 cap：只用 F1 val RankIC，F10 仅做算力/样本量诊断。

    返回并（非 dry-run 时）写入 ``logs/v2_cap_selection.json``。
    """
    # 预注册 §4.6：可行性门槛必须与文档冻结值逐值一致，不得因候选分数调整。
    if CAP_BUDGET_HOURS != 24.0 or CAP_EPOCH_BUDGET != 10:
        raise RuntimeError(
            f"可行性门槛常量与预注册 §4.6 冻结值不符："
            f"CAP_BUDGET_HOURS={CAP_BUDGET_HOURS}（应 24.0）、"
            f"CAP_EPOCH_BUDGET={CAP_EPOCH_BUDGET}（应 10）")
    # 正式预注册文本必须逐值声明门槛（与常量双向锁定）；自定义样例文件不承载冻结值。
    _assert_prereg_has_cap_anchors(PREREG_PATH)
    read_log: list[str] = []
    caps_payload: dict[str, Any] = {}

    for cap, label in CAP_CANDIDATES:
        fold_records: dict[str, Any] = {}
        window_counts = _load_window_counts(window_counts_dir, cap, read_log)
        for fold_name in PROBE_FOLDS:
            tag = f"{fold_name}_cap{label}"
            run_dir = cap_probe_root / tag / fold_name / f"run_s{seed}"
            metrics_path = run_dir / "epoch_metrics.json"
            identity_path = run_dir / "run_identity.json"
            record: dict[str, Any] = {"tag": tag, "run_dir": str(run_dir),
                                      "complete": False}
            if metrics_path.is_file() and identity_path.is_file():
                metrics = _read_json_guarded(metrics_path, read_log)
                identity = _read_json_guarded(identity_path, read_log)
                best_epoch = metrics.get("best_epoch")
                best_rank_ic: float | None = None
                for row in metrics.get("history") or []:
                    if row.get("epoch") == best_epoch:
                        value = row.get("val_rank_ic")
                        best_rank_ic = float(value) if value is not None else None
                        break
                if best_rank_ic is None and metrics.get("metric") == "rank_ic":
                    score = metrics.get("best_score")
                    best_rank_ic = float(score) if score is not None else None
                record.update({
                    "complete": best_rank_ic is not None,
                    "best_epoch": best_epoch,
                    "best_val_rank_ic": best_rank_ic,
                    "n_train": identity.get("n_train"),
                    "epochs_run": metrics.get("epochs_run"),
                })
            else:
                missing = [str(path.name) for path in (metrics_path, identity_path)
                           if not path.is_file()]
                record["missing"] = missing

            log_path = run_dir / "training.log"
            epoch_seconds = _measured_epoch_seconds(log_path)
            source = "measured"
            if epoch_seconds is None:
                epoch_seconds = (epoch_seconds_override or {}).get(cap)
                source = "override" if epoch_seconds is not None else "unavailable"
                if epoch_seconds is None:
                    epoch_seconds = FALLBACK_EPOCH_SECONDS.get(cap)
                    source = "fallback_estimate" if epoch_seconds is not None else "unavailable"
            record["epoch_seconds"] = epoch_seconds
            record["epoch_seconds_source"] = source
            # 样本量分母：优先 run_identity 的实测 n_train；run 尚未落盘时用
            # 样本量探针中该折的 windows_after_downsample 作预期样本量。
            if record.get("n_train") is None and window_counts is not None:
                record["n_train"] = window_counts.get(fold_name)
                record["n_train_source"] = "window_counts_expected"
            elif record.get("n_train") is not None:
                record["n_train_source"] = "run_identity"
            fold_records[fold_name] = record

        primary = fold_records[PRIMARY_FOLD_FOR_CAP]
        diagnostic = fold_records[DIAGNOSTIC_FOLD_FOR_CAP]
        # 选参信息只有 F1 val RankIC；F1 缺失或未完成 → 该档不可选。
        primary_complete = bool(primary["complete"])
        primary_rank_ic: float | None = primary.get("best_val_rank_ic")
        # 可行性诊断只用 F10 的 n_train 与单 epoch 实测耗时；预注册 §4.4 第 1 条
        # 明确 n_train「以 run_identity.json 为准」，探针预期样本量不算实测。
        diagnostic_source = diagnostic.get("epoch_seconds_source")
        diagnostic_epoch_seconds = diagnostic.get("epoch_seconds")
        diagnostic_n_train = diagnostic.get("n_train")
        diagnostic_n_train_source = diagnostic.get("n_train_source")
        if diagnostic_source == "measured":
            cost_evidence = "measured_only"
        elif diagnostic_source == "unavailable":
            cost_evidence = "unavailable"
        else:
            cost_evidence = "mixed_with_fallback"
        feasibility_measured = bool(
            diagnostic_source == "measured"
            and diagnostic_n_train_source == "run_identity")
        per_window_seconds = None
        if (feasibility_measured and diagnostic_epoch_seconds is not None
                and diagnostic_n_train):
            per_window_seconds = (float(diagnostic_epoch_seconds)
                                  / float(diagnostic_n_train))
        estimated_hours = _estimate_total_hours(
            window_counts, per_window_seconds, epoch_budget)
        estimated_hours_max = _estimate_total_hours(
            window_counts, per_window_seconds, MAX_EPOCHS_UPPER_BOUND)
        feasible = None if estimated_hours is None else bool(estimated_hours <= budget_hours)
        # 预注册 §4.4 第 1 条要求「给出实测依据」：F10 的 n_train 与单 epoch 耗时
        # 任一不是实测，该档判 feasibility_evidence="missing"，不参与选定。
        feasibility_evidence = "measured" if feasibility_measured else "missing"
        selection_eligible = bool(
            primary_complete and primary_rank_ic is not None
            and feasible is True and feasibility_evidence == "measured")

        # 仅披露用（旧「两端点算术平均」口径已废弃为诊断字段，不参与选择）。
        disclosed = [record["best_val_rank_ic"]
                     for record in fold_records.values()
                     if record.get("complete")
                     and record.get("best_val_rank_ic") is not None]
        diagnostic_mean_ic = (
            float(sum(disclosed) / len(disclosed)) if disclosed else None)

        caps_payload[label] = {
            "cap": cap,
            "cap_label": label,
            "folds": fold_records,
            "primary_fold": PRIMARY_FOLD_FOR_CAP,
            "primary_fold_complete": primary_complete,
            "selection_rank_ic": primary_rank_ic,
            "diagnostic_fold": DIAGNOSTIC_FOLD_FOR_CAP,
            "diagnostic_n_train": diagnostic_n_train,
            "diagnostic_n_train_source": diagnostic_n_train_source,
            "diagnostic_epoch_seconds": diagnostic_epoch_seconds,
            "diagnostic_epoch_seconds_source": diagnostic_source,
            "diagnostic_mean_val_rank_ic": diagnostic_mean_ic,
            "not_used_for_selection": True,
            "window_counts_available": window_counts is not None,
            "per_window_epoch_seconds": per_window_seconds,
            "estimated_total_hours": estimated_hours,
            "estimated_total_hours_at_max_epochs": estimated_hours_max,
            "feasible": feasible,
            "cost_evidence": cost_evidence,
            "feasibility_evidence": feasibility_evidence,
            "selection_eligible": selection_eligible,
        }

    # 逐档给出排除原因：证据不足与算力不可行必须分开，禁止混写。
    for item in caps_payload.values():
        reasons: list[str] = []
        if not item["primary_fold_complete"] or item["feasibility_evidence"] != "measured":
            reasons.append(EXCLUDED_INSUFFICIENT_EVIDENCE)
        if item["feasible"] is False:
            reasons.append(EXCLUDED_OVER_BUDGET)
        item["excluded_reasons"] = reasons
        item["excluded_reason"] = reasons[0] if reasons else None

    # 证据闸：任一候选档缺 F10 实测（run_identity 的 n_train + 实测 epoch 耗时）
    # 就整体不得定选 —— 否则「谁先跑完」会变成选参依据（规则缺陷）。
    missing_evidence = [
        label for label, item in caps_payload.items()
        if item["feasibility_evidence"] != "measured"]
    over_budget = [
        label for label, item in caps_payload.items()
        if item["feasible"] is False]
    f1_incomplete = [
        label for label, item in caps_payload.items()
        if not item["primary_fold_complete"]]

    # 只有「全部候选档都拿到实测证据」时才允许进入选参。
    eligible = [
        (item["cap"], item["selection_rank_ic"])
        for item in caps_payload.values()
        if item["selection_eligible"]
    ]

    selected_cap: int | None = None
    decided = False
    blocking: dict[str, list[str]] = {
        "missing_evidence": missing_evidence,
        "over_budget": over_budget,
    }
    if missing_evidence:
        decided = False
        reason = (
            "未定选：候选档 " + str(missing_evidence)
            + " 缺 F10 实测证据（非算力不可行），不得据此选参。")
    elif eligible:
        best_primary = max(score for _, score in eligible)
        tied = [cap for cap, score in eligible if abs(score - best_primary) <= 1e-12]
        selected_cap = max(tied, key=lambda item: _CAP_RANK[item])
        decided = True
        tie_note = "（并列取更大 cap 规则已触发）" if len(tied) > 1 else ""
        reason = (
            f"可行档中 F1 val RankIC 最高：cap={_cap_label(selected_cap)} "
            f"(F1 val RankIC {best_primary:.6f}){tie_note}。判据：预注册 §4.4 第 3/4 条；"
            f"不构成跨窗最优 cap。")
    else:
        decided = False
        missing_parts: list[str] = []
        for cap, label in CAP_CANDIDATES:
            item = caps_payload[label]
            if not item["primary_fold_complete"]:
                missing_parts.append(
                    f"cap={label} {PRIMARY_FOLD_FOR_CAP} 选参未完成（证据不足）")
            if item["feasible"] is False:
                missing_parts.append(f"cap={label} 预算内不可行（over_budget）")
            if item["feasible"] is None:
                missing_parts.append(f"cap={label} 成本无法判定（证据不足）")
        reason = ("尚未定选：不满足预注册 §4.4 的可选条件（"
                  + "；".join(missing_parts or ["无可行档"]) + "）。")

    # 物理隔离「先跑完者胜」：decided=True 时所有候选档必须都有实测证据。
    _assert_decision_consistent(decided, caps_payload)
    if not decided:
        selected_cap = None

    payload: dict[str, Any] = {
        "generated_at": _now(),
        "rule": ("预注册 §4.4：先用 F10 实测 n_train 与单 epoch 耗时外推 10 折总耗时，"
                 "排除预算内不可行档，再取 F1 val RankIC 最高者，并列取更大 cap；"
                 "任一候选档缺 F10 实测证据则整体不定选；不构成跨窗最优 cap"),
        "primary_fold": PRIMARY_FOLD_FOR_CAP,
        "diagnostic_fold": DIAGNOSTIC_FOLD_FOR_CAP,
        "probe_folds": list(PROBE_FOLDS),
        "selection_basis": "F1_val_rank_ic",
        "cross_window_generalization_verified": False,
        "epoch_budget": int(epoch_budget),
        "epoch_budget_note": (
            "实测早停 best_epoch 集中在 1–12（F1 两档 epochs_run=8），主预算取 10；"
            "estimated_total_hours 用该预算外推（现实口径）；"
            "estimated_total_hours_at_max_epochs 另按 50 epoch 给出理论上界（若早停不触发），"
            "上界不用于判不可行"),
        "epoch_budget_basis": "measured_best_epoch_distribution",
        "max_epochs_upper_bound": MAX_EPOCHS_UPPER_BOUND,
        "budget_hours": float(budget_hours),
        "caps": caps_payload,
        "excluded": {
            EXCLUDED_INSUFFICIENT_EVIDENCE: [
                label for label, item in caps_payload.items()
                if EXCLUDED_INSUFFICIENT_EVIDENCE in item["excluded_reasons"]],
            EXCLUDED_OVER_BUDGET: [
                label for label, item in caps_payload.items()
                if EXCLUDED_OVER_BUDGET in item["excluded_reasons"]],
        },
        "excluded_reason_note": (
            "insufficient_evidence 是 F10 实测缺失或 F1 选参未完成，"
            "不是算力不可行；over_budget 才是「外推 10 折总耗时 > budget_hours」"),
        "blocking": blocking,
        "f1_incomplete": f1_incomplete,
        "next_action": (
            "先完成 F10 三档训练再重跑 select-cap"
            if missing_evidence else
            ("先完成 F1 选参折训练再重跑 select-cap"
             if f1_incomplete else None)),
        "decided": decided,
        "selected_cap": selected_cap,
        "selected_cap_label": _cap_label(selected_cap) if decided else None,
        "reason": reason,
        "read_paths": sorted(read_log),
        "test_window_artifacts_read": False,
    }

    print("=" * 88)
    print(f"cap 选择（预注册 §4.4；F1 选参 / F10 仅可行性诊断；预算 {budget_hours:.0f}h / "
          f"epoch 预算 {epoch_budget}（实测 best_epoch 分布）+ "
          f"{MAX_EPOCHS_UPPER_BOUND} epoch 上界）")
    print("选参依据：F1 val RankIC（严格 pre-test）")
    print("F10 用途：仅算力/样本量诊断（其 val = F9 test，不参与选参）")
    for cap, label in CAP_CANDIDATES:
        item = caps_payload[label]
        print(f"\n[cap={label}] F1_complete={item['primary_fold_complete']} "
              f"F1_val_rank_ic={item['selection_rank_ic']} "
              f"F10_n_train={item['diagnostic_n_train']}"
              f"({item['diagnostic_n_train_source']}) "
              f"feasible={item['feasible']} "
              f"est_total_h({epoch_budget}ep)={item['estimated_total_hours']} "
              f"est_total_h({MAX_EPOCHS_UPPER_BOUND}ep上界)="
              f"{item['estimated_total_hours_at_max_epochs']} "
              f"cost_evidence={item['cost_evidence']} "
              f"feasibility_evidence={item['feasibility_evidence']} "
              f"eligible={item['selection_eligible']}")
        for fold_name in PROBE_FOLDS:
            rec = item["folds"][fold_name]
            status = "完成" if rec["complete"] else "未完成"
            detail = (f"best_epoch={rec.get('best_epoch')} "
                      f"val_rank_ic={rec.get('best_val_rank_ic')} "
                      f"n_train={rec.get('n_train')} "
                      f"epoch_sec={rec.get('epoch_seconds')}({rec.get('epoch_seconds_source')})")
            if rec.get("missing"):
                detail += f" 缺 {rec['missing']}"
            print(f"  {fold_name}: {status} {detail}")
        print(f"  诊断用两端点均值（不参与选参）={item['diagnostic_mean_val_rank_ic']}")
        if item["excluded_reasons"]:
            labeled = "；".join(_EXCLUDED_REASON_LABEL[r] for r in item["excluded_reasons"])
            print(f"  排除原因：{labeled}")
    print("\n" + "-" * 88)
    print(f"decided={decided} selected_cap={payload['selected_cap_label']}")
    print(f"依据：{reason}")
    print(f"排除清单：证据不足 {missing_evidence}；超预算 {over_budget}")
    print(f"本次读取 {len(read_log)} 个文件，均不在 test 窗产物目录下")

    if prereg_path is not None:
        _assert_prereg_consistent(Path(prereg_path))

    target_path: Path | None = None
    if not dry_run and selection_path is not None:
        base = Path(selection_path)
        # 未定选只写 pending，绝不让下游 train --cap 误取临时结论。
        if decided:
            target_path = base
        else:
            target_path = base.with_name(f"{base.stem}.pending{base.suffix or '.json'}")
        _write_json(target_path, payload)
        print(f"已写入 {target_path}（{'已定选' if decided else '未定选 pending'}）")

    # 最后一行固定为结论句，便于日志巡检。
    if missing_evidence:
        print(f"未定选：候选档 {missing_evidence} 缺 F10 实测证据"
              f"（非算力不可行），不得据此选参。")
    elif not decided:
        print(f"未定选：{reason}")
    else:
        print(f"已定选：cap={payload['selected_cap_label']}（{reason}）")
    return payload


def _assert_decision_consistent(decided: bool,
                                caps_payload: dict[str, dict[str, Any]]) -> None:
    """是否定选必须与证据状态自洽：定选时所有候选档都须有 F10 实测证据。"""
    if not decided:
        return
    unevidenced = [label for label, item in caps_payload.items()
                   if item.get("feasibility_evidence") != "measured"]
    if unevidenced:
        raise RuntimeError(
            f"选参越界：decided=True 但候选档 {unevidenced} 缺 F10 实测证据"
            f"（不得因先跑完而定选）")


def _assert_prereg_consistent(prereg_path: Path) -> None:
    """预注册必须仍声明 F1 选参、F10 不参与选参；否则判定文档与代码漂移。"""
    if not prereg_path.is_file():
        raise RuntimeError(f"预注册口径与脚本不一致：找不到预注册文件 {prereg_path}")
    text = prereg_path.read_text(encoding="utf-8")
    missing = [phrase for phrase in PREREG_REQUIRED_PHRASES if phrase not in text]
    if missing:
        raise RuntimeError(f"预注册口径与脚本不一致：{prereg_path} 缺少 {missing}")


def _assert_prereg_has_cap_anchors(prereg_path: Path) -> None:
    """预注册 §4.6 可行性门槛文本校验：缺小节或缺锚点即说明文档与代码漂移。"""
    if not prereg_path.is_file():
        raise RuntimeError(f"预注册口径与脚本不一致：找不到预注册文件 {prereg_path}")
    text = prereg_path.read_text(encoding="utf-8")
    if CAP_PREREG_SECTION not in text:
        raise RuntimeError(
            f"预注册口径与脚本不一致：{prereg_path} 缺少小节 {CAP_PREREG_SECTION!r}")
    missing_anchors = [phrase for phrase in CAP_PREREG_ANCHORS if phrase not in text]
    if missing_anchors:
        raise RuntimeError(
            f"预注册口径与脚本不一致：{prereg_path} 缺少 §4.6 可行性门槛锚点 "
            f"{missing_anchors}")


def _drift_label(clean: bool, drift: list[str]) -> str:
    """分组漂移标签：零漂移记为 ``一致``，否则 ``漂移(N)``。"""
    return "一致" if clean else f"漂移({len(drift)})"


def _stage_fingerprint_status(root: Path) -> dict[str, Any]:
    """阶段产物根下的 ``source_fingerprint.json`` 状态（缺失 / 一致 / 不一致）。

    训练链与评估链分开判定：训练期间只改评估编排代码时，``train_label`` 仍为
    ``一致``，不会把训练产物误报为失效；``label`` 保留整体口径供旧调用点使用。
    """
    path = Path(root) / "source_fingerprint.json"
    if not path.is_file():
        return {"path": str(path), "exists": False, "label": "缺失",
                "train_label": "-", "eval_label": "-",
                "consistent": None, "mismatched": []}
    try:
        diff = rf.diff_fingerprint(path)
    except (json.JSONDecodeError, OSError):
        return {"path": str(path), "exists": True, "label": "不可解析",
                "train_label": "不可解析", "eval_label": "不可解析",
                "consistent": None, "mismatched": []}
    mismatched = sorted(diff["train_drift"] + diff["eval_drift"])
    consistent = not mismatched
    payload = {
        "path": str(path), "exists": True,
        "consistent": consistent, "mismatched": mismatched,
        "train_drift": diff["train_drift"], "eval_drift": diff["eval_drift"],
        "missing": diff["missing"],
        "train_label": _drift_label(diff["train_clean"], diff["train_drift"]),
        "eval_label": _drift_label(diff["eval_clean"], diff["eval_drift"]),
    }
    if consistent:
        payload["label"] = "一致"
    else:
        payload["label"] = f"不一致({len(mismatched)} files)"
    return payload


# --------------------------------------------------------------------------- #
# train / infer / backtest / continuous / neighborhood
# --------------------------------------------------------------------------- #
def run_train(*, cap: int | None, seed: int = 42, folds: list[str] | None = None,
              num_workers: int = 2, out_root: Path | None = None,
              batch_size: int = 1024, lr: float = 1.2e-3,
              epochs: int | None = None, patience: int | None = None,
              min_free_gb: float = 4.0, dry_run: bool = False,
              train_protocol: str | None = None) -> dict[str, Any]:
    """逐折串行训练（一次一个 fold）；``run_identity.json`` 存在即跳过。"""
    protocol = _resolve_protocol(train_protocol)
    selected = _resolve_folds(folds)
    out_root = Path(out_root) if out_root is not None else resolve_roots(protocol)["train"]
    _assert_not_d0(out_root)
    # 写路径身份保护：显式 ``out_root`` 同样受约束（不得 half_year 写 expanding 根、
    # 不得 expanding 写 half_year 根）。
    assert_out_root_writable(out_root, protocol, expanding_root=DEFAULT_TRAIN_ROOT)
    progress_path = out_root / "train_progress.json"
    progress: dict[str, Any] = {
        "cap": cap, "cap_label": _cap_label(cap), "seed": seed,
        "started_at": _now(), "folds": {},
    }
    if protocol != "expanding":
        # 仅非默认协议追加身份字段：expanding 产物保持既有结构不变。
        progress["train_protocol"] = protocol

    for fold_name in selected:
        run_dir = out_root / fold_name / f"run_s{seed}"
        identity = run_dir / "run_identity.json"
        if identity.is_file():
            # 续跑/跳过分支：既有产物身份必须与请求协议一致，否则拒绝复用。
            assert_protocol_matches_run_identity(identity, protocol, fold_set="v2")
            best = _best_metrics(run_dir) or {}
            print(f"[{fold_name}] 已完成，跳过（best_epoch={best.get('best_epoch')} "
                  f"val_rank_ic={best.get('best_val_rank_ic')}）", flush=True)
            progress["folds"][fold_name] = {
                "status": "skipped", "run_dir": str(run_dir),
                "best_epoch": best.get("best_epoch"),
                "best_val_rank_ic": best.get("best_val_rank_ic"),
            }
            progress["updated_at"] = _now()
            if not dry_run:
                _write_json(progress_path, progress)
            continue

        if not dry_run:
            free_gb = wait_for_memory(min_free_gb)
            print(f"[{fold_name}] 可用内存 {free_gb:.2f}GB，开始训练", flush=True)

        cmd: list[str | Path] = [
            sys.executable, "-m", "scripts.research.walkforward_train",
            "--fold", fold_name, "--fold-set", "v2", "--seed", str(seed),
            "--train_protocol", protocol,
            "--batch_size", str(batch_size), "--lr", str(lr),
            "--num_workers", str(num_workers),
            "--max_windows_per_code", _cap_cli_value(cap),
            "--out-root", str(out_root), "--run-suffix", f"_s{seed}",
        ]
        if epochs is not None:
            cmd += ["--epochs", str(epochs)]
        if patience is not None:
            cmd += ["--patience", str(patience)]

        started = time.perf_counter()
        run_command(cmd, dry_run=dry_run)
        elapsed = time.perf_counter() - started
        best = _best_metrics(run_dir) or {}
        print(f"[{fold_name}] 结束，用时 {elapsed / 60:.2f} min，"
              f"best_epoch={best.get('best_epoch')} "
              f"val_rank_ic={best.get('best_val_rank_ic')}", flush=True)
        progress["folds"][fold_name] = {
            "status": "planned" if dry_run else "done",
            "run_dir": str(run_dir),
            "elapsed_sec": None if dry_run else round(elapsed, 2),
            "best_epoch": best.get("best_epoch"),
            "best_val_rank_ic": best.get("best_val_rank_ic"),
        }
        progress["updated_at"] = _now()
        if not dry_run:
            _write_json(progress_path, progress)

    return progress


def run_infer(*, seed: int = 42, folds: list[str] | None = None,
              old_root: Path | None = None,
              out_root: Path | None = None,
              batch_size: int = 1024, num_workers: int = 0,
              dry_run: bool = False,
              train_protocol: str | None = None) -> list[str]:
    """逐折完整日历推理（``require_labels=False``）；preds+meta 齐备即跳过。"""
    protocol = _check_protocol(train_protocol)
    selected = _resolve_folds(folds)
    roots = resolve_roots(protocol, infer_root=out_root)
    old_root = Path(old_root) if old_root is not None else resolve_roots(protocol)["train"]
    out_root = roots["infer"]
    _assert_not_d0(out_root)
    completed: list[str] = []
    for fold_name in selected:
        fold_dir = out_root / fold_name
        if (fold_dir / "preds.npz").is_file() and (fold_dir / "preds_meta.json").is_file():
            # 跳过分支：必须先确认既有推理产物身份与请求协议一致（旧 meta 无协议
            # 字段时溯源到权威 run_identity.json）。
            assert_preds_meta_protocol(
                fold_dir / "preds_meta.json", protocol,
                train_root=old_root, fold_set="v2")
            print(f"[{fold_name}] 推理已完成，跳过", flush=True)
            completed.append(fold_name)
            continue
        cmd: list[str | Path] = [
            sys.executable, "-m", "scripts.research.walkforward_fullcalendar",
            "--fold-set", "v2", "--train_protocol", protocol,
            "--old-root", str(old_root), "--out-root", str(out_root),
            "--run-dir", f"run_s{seed}", "--folds", fold_name,
            "--batch_size", str(batch_size), "--num_workers", str(num_workers),
        ]
        run_command(cmd, dry_run=dry_run)
        completed.append(fold_name)
    return completed


def backtest_root(with_st_filter: bool, out_root: Path | None = None) -> Path:
    """回测产物根：``--with-st-filter`` 必须写独立目录，不得与主口径混放。

    显式 ``out_root`` 与 ST 过滤同时给出时自动追加 ``_stfilter`` 后缀，
    保证两套口径永远落在不同目录。
    """
    if out_root is None:
        return DEFAULT_BT_STFILTER_ROOT if with_st_filter else DEFAULT_BT_ROOT
    base = Path(out_root)
    if with_st_filter and not base.name.endswith("_stfilter"):
        return base.with_name(f"{base.name}_stfilter")
    return base


def run_backtest(*, folds: list[str] | None = None,
                 preds_root: Path | None = None,
                 out_root: Path | None = None, with_st_filter: bool = False,
                 dry_run: bool = False,
                 train_protocol: str | None = None) -> list[str]:
    """逐折回测；``backtest.json`` 存在即跳过。主口径默认不开 ST 过滤。"""
    protocol = _check_protocol(train_protocol)
    selected = _resolve_folds(folds)
    roots = resolve_roots(protocol, infer_root=preds_root)
    preds_root = roots["infer"]
    target_root = backtest_root(with_st_filter, out_root or roots["backtest"])
    _assert_not_d0(target_root)
    done: list[str] = []
    for fold_name in selected:
        result_path = target_root / fold_name / "backtest.json"
        if result_path.is_file():
            # 跳过分支：backtest.json 的 train_protocol 是 CLI 自描述，需用其
            # fold 窗口（可核内容）交叉验证；不一致或无法溯源即拒绝复用。
            assert_fold_artifact_protocol(result_path, protocol, fold_set="v2")
            print(f"[{fold_name}] 回测已完成，跳过（{result_path}）", flush=True)
            done.append(fold_name)
            continue
        preds = preds_root / fold_name / "preds.npz"
        if not preds.is_file() and not dry_run:
            raise FileNotFoundError(f"[{fold_name}] 缺完整日历 preds：{preds}")
        cmd: list[str | Path] = [
            sys.executable, "-m", "scripts.research.walkforward_eval",
            "--fold-set", "v2", "--train_protocol", protocol,
            "--fold", fold_name, "--backtest",
            "--preds", str(preds), "--out-root", str(target_root),
        ]
        if with_st_filter:
            cmd.append("--st-filter")
        run_command(cmd, dry_run=dry_run)
        done.append(fold_name)
    return done


def load_index_trading_days(*, index_dir: str | Path | None = None) -> list[str]:
    """读取指数（``000300.SH``）交易日历（ISO 日期升序）；文件缺失显式报错。

    覆盖核验的权威日历只能来自指数数据，不能用折表的日历日替代：v2 折表用日历日
    定义 test 窗（``2020-10-01`` 是国庆休市），而 ``signal_start`` 是**首个实际预测
    归属日**。索引目录默认复用 ``walkforward_eval`` 的平台口径常量。
    """
    import pandas as pd

    from scripts.research.walkforward_eval import (
        DEFAULT_BENCHMARK,
        DEFAULT_INDEX_DIR_POSIX,
        DEFAULT_INDEX_DIR_WIN,
    )

    if index_dir is not None:
        resolved = Path(index_dir)
    else:
        resolved = Path(DEFAULT_INDEX_DIR_WIN if sys.platform == "win32"
                        else DEFAULT_INDEX_DIR_POSIX)
    path = resolved / f"{DEFAULT_BENCHMARK}.parquet"
    if not path.is_file():
        raise RuntimeError(
            f"[continuous] 指数日历缺失 {path}；覆盖核验需要首个/末个实际交易日")
    frame = pd.read_parquet(path, columns=["kline_time"])
    return sorted({pd.Timestamp(value).normalize().date().isoformat()
                   for value in frame["kline_time"]})


def declared_trading_window(
    declared_start: str, declared_end: str,
    *, calendar: Sequence[str] | None = None,
) -> tuple[str, str]:
    """声明窗 ``[declared_start, declared_end]`` 内的首个/末个实际交易日。

    ``calendar`` 显式给出时直接使用（测试注入点），缺省读取指数交易日历。
    """
    days = sorted(calendar if calendar is not None else load_index_trading_days())
    inside = [day for day in days if declared_start <= day <= declared_end]
    if not inside:
        raise RuntimeError(
            f"[continuous] 声明窗 {declared_start}~{declared_end} 内无交易日；"
            f"交易日历不含该区间（共 {len(days)} 天）")
    return inside[0], inside[-1]


def _verify_continuous(out_path: Path, expected_start: str, expected_end: str,
                       *, calendar: Sequence[str] | None = None,
                       train_protocol: str | None = None,
                       preds_root: str | Path | None = None) -> dict[str, Any]:
    """核对连续账户产物确为 v2 折表口径，并核对账户执行日/NAV 实际覆盖。

    信号跨度按**实际交易日**而不是声明窗日历日：折表用日历日定义 test 窗
    （``COVERAGE_START_V2=2020-10-01`` 是国庆休市），连续账户产物的 ``signal_start``
    是首个预测归属日（``2020-10-09``）。因此要求
    ``signal_start == 首个交易日`` 且 ``signal_end == 末个交易日``：晚于首个交易日
    说明缺日，早于声明窗起点说明越界，两者都必须报错。

    信号跨度之外还必须核对**账户执行日/NAV 覆盖**（``strategy_span``）：信号日齐全
    不代表账户真跑满全窗，``strategy_span.start`` 可能比首个信号日更早（锚点日只有
    初始资金、无信号）。要求它覆盖整个声明窗、且 ``periods`` 与 ``n_periods`` 一致。

    折表口径核验项：
    1. ``fold_set == "v2"``、``fold_names == F1..F10``、``fold_slices`` 折名集合同为
       F1..F10（防再次静默落到 D0 的 8 折）；
    2. ``benchmark_declared_span.end == 声明覆盖终点``、``start`` 落在声明窗首个交易日
       附近（``expected_start`` 与首个实际交易日之间）。
    """
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    if train_protocol is not None:
        # 身份核验：连续账户产物已写协议时以它为准；未写则溯源到各折源预测。
        assert_continuous_artifact_protocol(out_path, train_protocol, fold_set="v2",
                                           preds_root=preds_root)
    start = payload.get("signal_start")
    end = payload.get("signal_end")
    first_trading_day, last_trading_day = declared_trading_window(
        expected_start, expected_end, calendar=calendar)
    if (start, end) != (first_trading_day, last_trading_day):
        raise RuntimeError(
            f"[continuous] 账户跨度不符：声明窗 {expected_start}~{expected_end}，"
            f"解析出的实际交易日 {first_trading_day}~{last_trading_day}，"
            f"产物实际 {start}~{end}；判据数据不完整")

    expected_names = list(FOLD_NAMES_V2)
    fold_set = payload.get("fold_set")
    if fold_set != "v2":
        raise RuntimeError(
            f"[continuous] fold_set={fold_set!r} 不是 v2；产物来自别的折表（缺 --fold-set v2）")
    fold_names = payload.get("fold_names")
    if list(fold_names or []) != expected_names:
        raise RuntimeError(
            f"[continuous] fold_names={fold_names} 与 v2 折表 {expected_names} 不符")
    slice_names = [item.get("fold") for item in payload.get("fold_slices") or []]
    if set(slice_names) != set(expected_names):
        raise RuntimeError(
            f"[continuous] fold_slices 折名 {sorted(set(slice_names))} 与 v2 折表 "
            f"{expected_names} 不符；产物来自别的折表（缺 --fold-set v2）")

    declared_span = payload.get("benchmark_declared_span") or {}
    if declared_span.get("end") != expected_end:
        raise RuntimeError(
            f"[continuous] benchmark_declared_span.end={declared_span.get('end')} "
            f"与声明覆盖终点 {expected_end} 不符；产物折表口径不一致")
    declared_start = declared_span.get("start")
    if not isinstance(declared_start, str) or not (
            expected_start <= declared_start <= first_trading_day):
        raise RuntimeError(
            f"[continuous] benchmark_declared_span.start={declared_start!r} 不在声明窗首个"
            f"交易日附近（{expected_start}~{first_trading_day}）")

    strategy_span = payload.get("strategy_span") or {}
    span_start = strategy_span.get("start")
    span_end = strategy_span.get("end")
    if not isinstance(span_start, str) or span_start > first_trading_day:
        raise RuntimeError(
            f"[continuous] strategy_span.start={span_start!r} 晚于首个交易日 "
            f"{first_trading_day}；账户执行日未覆盖全窗")
    if not isinstance(span_end, str) or span_end < last_trading_day:
        raise RuntimeError(
            f"[continuous] strategy_span.end={span_end!r} 早于末个交易日 "
            f"{last_trading_day}；账户执行日未覆盖全窗")
    periods = payload.get("periods")
    if periods != strategy_span.get("n_periods"):
        raise RuntimeError(
            f"[continuous] periods={periods!r} 与 strategy_span.n_periods="
            f"{strategy_span.get('n_periods')!r} 不一致；NAV 覆盖与收益期数不匹配")

    print(f"[continuous] 账户跨度 {start}~{end} 核验通过；"
          f"fold_set=v2 折数={len(expected_names)}；"
          f"strategy_span={span_start}~{span_end} periods={periods}", flush=True)
    return payload


def run_continuous(*, folds: list[str] | None = None,
                   preds_root: Path | None = None,
                   out_root: Path | None = None,
                   index_dir: str | Path | None = None,
                   dry_run: bool = False,
                   train_protocol: str | None = None) -> Path:
    """连续账户（折间不重置资金）；``continuous_account.json`` 存在即跳过。

    ``index_dir`` 只用于覆盖核验的交易日历（``None`` 走平台默认索引目录）。
    """
    protocol = _check_protocol(train_protocol)
    selected = _resolve_folds(folds)
    roots = resolve_roots(protocol, infer_root=preds_root, continuous_root=out_root)
    preds_root = roots["infer"]
    out_root = roots["continuous"]
    _assert_not_d0(out_root)
    out_path = out_root / "continuous_account.json"
    if out_path.is_file():
        # 跳过分支：连续账户产物的身份必须与请求协议一致。
        assert_continuous_artifact_protocol(out_path, protocol, fold_set="v2")
        print(f"[continuous] 已完成，跳过（{out_path}）", flush=True)
        return out_path
    if not dry_run:
        # 新增写入前：既有连续账户产物（若有）不得被跨协议覆写。
        assert_out_root_writable(out_root, protocol,
                                 expanding_root=DEFAULT_CONTINUOUS_ROOT)
    preds_paths = [preds_root / name / "preds.npz" for name in selected]
    if not dry_run:
        missing = [str(path) for path in preds_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"[continuous] 缺 preds：{missing}")
    cmd: list[str | Path] = [
        sys.executable, "-m", "scripts.research.walkforward_continuous",
        "--fold-set", "v2", "--train_protocol", protocol,
        "--preds", *[str(path) for path in preds_paths],
        "--out-root", str(out_root),
    ]
    run_command(cmd, dry_run=dry_run)
    if not dry_run:
        _verify_continuous(out_path, COVERAGE_START_V2, COVERAGE_END_V2,
                           calendar=load_index_trading_days(index_dir=index_dir),
                           train_protocol=protocol, preds_root=preds_root)
    return out_path


NEIGHBORHOOD_THRESHOLDS: tuple[int, ...] = (590, 595, 598, 600, 602, 605, 610)
NEIGHBORHOOD_BAND = 5
NEIGHBORHOOD_PRIMARY = 600


def run_neighborhood(*, folds: list[str] | None = None,
                     preds_root: Path | None = None,
                     out_root: Path | None = None,
                     dry_run: bool = False,
                     train_protocol: str | None = None) -> list[str]:
    """网格 2（阈值局部邻域）逐折回测；``backtest.json`` 存在即跳过。"""
    protocol = _check_protocol(train_protocol)
    selected = _resolve_folds(folds)
    roots = resolve_roots(protocol, infer_root=preds_root, neighborhood_root=out_root)
    preds_root = roots["infer"]
    out_root = roots["neighborhood"]
    _assert_not_d0(out_root)
    done: list[str] = []
    for fold_name in selected:
        result_path = out_root / fold_name / "backtest.json"
        if result_path.is_file():
            assert_fold_artifact_protocol(result_path, protocol, fold_set="v2")
            print(f"[{fold_name}] 邻域已完成，跳过", flush=True)
            done.append(fold_name)
            continue
        preds = preds_root / fold_name / "preds.npz"
        if not preds.is_file() and not dry_run:
            raise FileNotFoundError(f"[{fold_name}] 缺完整日历 preds：{preds}")
        cmd: list[str | Path] = [
            sys.executable, "-m", "scripts.research.walkforward_eval",
            "--fold-set", "v2", "--train_protocol", protocol,
            "--fold", fold_name, "--backtest",
            "--preds", str(preds), "--out-root", str(out_root),
            "--thresholds", *[str(value) for value in NEIGHBORHOOD_THRESHOLDS],
            "--neighborhood-band", str(NEIGHBORHOOD_BAND),
            "--primary-threshold", str(NEIGHBORHOOD_PRIMARY),
        ]
        run_command(cmd, dry_run=dry_run)
        done.append(fold_name)
    return done


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def _criteria_view(summary: dict[str, Any], mode: str,
                   causality_verified: bool) -> dict[str, Any]:
    """把 ``walkforward_eval.summarize`` 的结果整理成 #1–#10 逐条状态。"""
    criteria = (summary.get("criteria") or {}).get(mode) or {}
    per_fold = summary.get("per_fold") or {}
    names = list(per_fold)

    def _collect(key: str) -> dict[str, bool]:
        return {name: bool(per_fold[name][mode].get(key)) for name in names}

    c1 = _collect("c1_return_nonneg")
    c2 = _collect("c2_excess_positive")
    c3 = _collect("c3_holdings_le_10")

    items = [
        {"id": 1, "name": "单折税后收益非负（逐折）", "kind": "per_fold",
         "detail": c1, "ok": all(c1.values()) if c1 else False},
        {"id": 2, "name": "单折超额为正（逐折）", "kind": "per_fold",
         "detail": c2, "ok": all(c2.values()) if c2 else False},
        {"id": 3, "name": "单折峰值持仓 ≤10（逐折）", "kind": "per_fold",
         "detail": c3, "ok": all(c3.values()) if c3 else False},
        {"id": 4, "name": f"联合通过折数 ≥ {MIN_PASS_FOLDS_V2}/{len(FOLD_NAMES_V2)}",
         "kind": "gate", "detail": criteria.get("c4_pass_folds"),
         "ok": bool(criteria.get("c4_ok"))},
        {"id": 5, "name": "负超额折数 ≤3", "kind": "gate",
         "detail": criteria.get("c5_negative_excess_folds"),
         "ok": bool(criteria.get("c5_ok"))},
        {"id": 6, "name": "剔除最高超额一折后均值 >0", "kind": "gate",
         "detail": criteria.get("c6_mean_excess_drop_best"),
         "ok": bool(criteria.get("c6_ok"))},
        {"id": 7, "name": "邻域同号", "kind": "gate",
         "detail": criteria.get("c7_neighborhood_all_same_sign"),
         "ok": bool(criteria.get("c7_neighborhood_all_same_sign"))},
        {"id": 8, "name": "排名 Spearman ≥0.5", "kind": "gate",
         "detail": criteria.get("c8_spearman_mean"),
         "ok": bool(criteria.get("c8_ok"))},
        {"id": 9, "name": "平台极差 ≤15pp", "kind": "gate",
         "detail": criteria.get("c9_plateau_range_max"),
         "ok": bool(criteria.get("c9_plateau_range_ok"))},
        {"id": 10, "name": "因果性（§7.1，由 tests 承载）", "kind": "manual",
         "detail": "verified" if causality_verified else "unverified",
         "ok": bool(causality_verified)},
    ]
    return {
        "mode": mode,
        "folds_present": names,
        "missing_folds": summary.get("missing_folds"),
        "criteria": items,
        # 预注册 §5.3：10 条全部满足才算通过。#1–#3 是逐折布尔字段（逐折列示），
        # ``per_fold_all_ok`` 是其字面 AND；``gates_passed`` 只统计 #4–#9 门禁；
        # ``all_passed`` 按「10 条全过」计算，是最终判定口径。
        "per_fold_all_ok": bool(
            all(item["ok"] for item in items if item["kind"] == "per_fold")),
        "gates_passed": bool(all(item["ok"] for item in items if item["kind"] == "gate")),
        "all_passed": bool(items and all(item["ok"] for item in items)),
    }


def run_unittest_module(module: str) -> dict[str, Any]:
    """运行单个 unittest 模块并返回摘要（#10 因果性证据必须来自实际运行）。"""
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", module],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    match = _TEST_SUMMARY_LINE.search(output)
    tests_run = int(match.group(1)) if match else None
    tail = [line for line in output.strip().splitlines() if line.strip()][-6:]
    return {
        "module": module,
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "tests_run": tests_run,
        "tail": tail,
    }


def collect_causality_evidence() -> dict[str, Any]:
    """按固定清单逐模块实际运行并汇总；全部通过才算证据成立。"""
    modules = {module: run_unittest_module(module) for module in CAUSALITY_EVIDENCE_MODULES}
    return {
        "modules": modules,
        "all_ok": all(item["ok"] for item in modules.values()),
    }


def _same_root(left: Path, right: Path) -> bool:
    """两个产物根是否指向同一目录（``..``/相对路径也视为同一根）。"""
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:  # pragma: no cover - 路径无法解析时保守按不同根处理
        return Path(left) == Path(right)


def _check_cross_root_tax_consistency(main_summary: dict[str, Any],
                                      pre_summary: dict[str, Any],
                                      main_root: Path,
                                      pre_root: Path) -> str | None:
    """校验两根税口径一致并返回统一口径（不一致即 raise）。

    ``verdict`` 只有**一份**税标，却同时承载来自两根的判据（``target`` 取自
    ``pre_root``，``rolling`` 取自 ``main_root``）。两根口径不同时，任何单份税标
    都会把一根的口径套到另一根的结果上（混语义），因此这里 fail-closed。

    同根情形（``bt_root`` 与邻域根解析为同一目录）：两份 summary 读的是同一批
    产物，口径必然相同，故不会误报；若真的不同，说明两次汇总自相矛盾，同样
    必须拒绝（不得静默取其一）。
    """
    main_policy = main_summary.get("dividend_tax_policy")
    pre_policy = pre_summary.get("dividend_tax_policy")
    if main_policy == pre_policy:
        return pre_policy if pre_policy is not None else main_policy
    if _same_root(main_root, pre_root):
        raise ValueError(
            "同一产物根两次汇总的税口径自相矛盾，拒绝生成 verdict："
            f"root={main_root}，main 视角={main_policy!r}，"
            f"neighborhood 视角={pre_policy!r}")
    raise ValueError(
        "跨根税口径不一致，拒绝生成 verdict（单份税标会混语义）："
        f"main_root={main_root} dividend_tax_policy={main_policy!r}；"
        f"pre_root={pre_root} dividend_tax_policy={pre_policy!r}")


def run_summary(*, bt_root: Path | None = None,
                neighborhood_root: Path | None = None,
                causality_verified: bool = False,
                dry_run: bool = False,
                train_protocol: str | None = None) -> dict[str, Any] | None:
    """调用 ``walkforward_eval.summarize`` 并打印 #1–#10。

    预注册 §5.1/§5.2 的 #7/#8/#9 只在显式阈值网格（590…610, band=5）上成立，
    因此 v2 的 ``summary`` 是**硬门禁**：``neighborhood_root`` 下 10 折必须齐全，
    否则返回 ``None``（CLI 非零退出）并提示先跑 ``neighborhood``；**不**回退到
    18 点 target×buffer 网格（那会重新引入 D0 语义混杂缺陷）。

    税务口径：本工具**只汇总、不声明**税口径，``summarize`` 以各折产物自身记录的
    ``dividend_tax_policy`` 为准（缺字段按默认 ``pretax``）；产物之间口径不一致时
    ``summarize`` 直接 raise（不静默取其一）。本工具不提供切换税口径的开关，
    也不会把非默认口径产物当作 ``pretax`` 汇总。

    ``verdict.json`` 只有**一份**税标，却同时承载两根的判据（``target`` 取自
    ``neighborhood_root``，``rolling`` 取自 ``bt_root``）。因此 ``run_summary``
    在落盘前强制校验两根口径一致：不一致即 raise ``ValueError``（列出两根口径与
    根路径），绝不把其中一根的税标套到另一根的结果上。两根解析为同一目录时
    同一批产物只有一份口径，不会误报；若两份汇总给出不同口径（自相矛盾）也同样
    拒绝。

    ``--causality-verified`` 置位时必须同时提供 4 个固定因果性用例的实际运行结果：
    脚本会逐个运行并记录；任一模块失败即拒绝置位。
    """
    protocol = _check_protocol(train_protocol)
    roots = resolve_roots(protocol, bt_root=bt_root, neighborhood_root=neighborhood_root)
    bt_root = roots["backtest"]
    neighborhood_root = roots["neighborhood"]
    if dry_run:
        print(f"[dry-run] summarize(out_root={bt_root}, fold_set='v2', "
              f"train_protocol='{protocol}')", flush=True)
        print(f"[dry-run] 邻域硬门禁根={neighborhood_root}；"
              f"因果性证据 {list(CAUSALITY_EVIDENCE_MODULES)}", flush=True)
        return None

    # 冻结产物只读：summary 会写 summary.json / verdict.json，落在冻结前缀下必须
    # 在计算与写盘之前直接拒绝（与 walkforward_eval.summarize 的写保护同一清单）。
    rf.assert_writable(bt_root / "summary.json")
    rf.assert_writable(neighborhood_root / "summary.json")
    rf.assert_writable(bt_root / "verdict.json")

    from scripts.research import walkforward_eval as wf

    missing_neighborhood = [
        name for name in FOLD_NAMES_V2
        if not (neighborhood_root / name / "backtest.json").is_file()]
    if missing_neighborhood:
        print(f"[summary] 邻域产物不齐（缺 {missing_neighborhood}）："
              f"预注册 §5.1/§5.2 的 #7/#8/#9 只在显式阈值网格上有定义，"
              f"请先跑 neighborhood 阶段（{neighborhood_root}）", file=sys.stderr)
        return None

    bt_present = [name for name in FOLD_NAMES_V2
                  if (bt_root / name / "backtest.json").is_file()]
    if not bt_present:
        print(f"[summary] {bt_root} 下没有任何验收折 backtest.json，"
              f"无法计算判据；请先跑 backtest 阶段", file=sys.stderr)
        return None

    main_summary = wf.summarize(out_root=str(bt_root), fold_set="v2",
                                train_protocol=protocol)
    print("\n[summary] 按预注册 §5.1/§5.2 的阈值局部带汇总邻域网格")
    pre_summary = wf.summarize(
        out_root=str(neighborhood_root), fold_set="v2",
        neighborhood_band=NEIGHBORHOOD_BAND, primary_threshold=NEIGHBORHOOD_PRIMARY,
        train_protocol=protocol)
    # verdict 只有一份税标，却同时承载 pre（target）与 main（rolling）两根的判据：
    # 两根口径不同即没有任何单份税标可安全转述，必须 fail-closed。
    unified_tax_policy = _check_cross_root_tax_consistency(
        main_summary, pre_summary, bt_root, neighborhood_root)

    causality = collect_causality_evidence()
    if causality_verified and not causality["all_ok"]:
        failed = [name for name, item in causality["modules"].items() if not item["ok"]]
        raise ValueError(
            f"--causality-verified 被拒绝：因果性证据用例未通过 {failed}"
            f"（{list(CAUSALITY_EVIDENCE_MODULES)}）")
    causality_ok = bool(causality_verified and causality["all_ok"])

    primary_view = _criteria_view(pre_summary, "target", causality_ok)
    prereg_sha = _sha256_file(PREREG_PATH)
    verdict = {
        "protocol": "v2",
        "generated_at": _now(),
        "fold_set": "v2",
        "train_protocol": protocol,
        "prereg": {"path": str(PREREG_PATH), "sha256": prereg_sha},
        "prereg_path": str(PREREG_PATH),
        "prereg_sha256": prereg_sha,
        "prereg_exists": PREREG_PATH.is_file(),
        "source_fingerprint": rf.collect_source_fingerprints(REPO_ROOT),
        "source_fingerprints": _source_fingerprints(),
        "git_head": _git_head(),
        "criteria_source": "neighborhood",
        "neighborhood_band": NEIGHBORHOOD_BAND,
        "primary_threshold": NEIGHBORHOOD_PRIMARY,
        "neighborhood_thresholds": list(NEIGHBORHOOD_THRESHOLDS),
        # 税口径：两根校验一致后原样转述（本工具不声明、不切换税口径）。
        "dividend_tax_policy": unified_tax_policy,
        "dividend_tax_policy_source": pre_summary.get("dividend_tax_policy_source"),
        "dividend_tax_policy_per_fold": pre_summary.get(
            "dividend_tax_policy_per_fold"),
        "dividend_tax_policy_assumed_default_folds": pre_summary.get(
            "dividend_tax_policy_assumed_default_folds"),
        "main_summary": str(bt_root / "summary.json"),
        "neighborhood_summary": str(neighborhood_root / "summary.json"),
        "target": primary_view,
        "rolling": _criteria_view(main_summary, "rolling", causality_ok),
        "causality_verified": bool(causality_verified),
        "causality_evidence": causality,
        "passed": bool(primary_view["all_passed"]),
        "gates_passed": bool(primary_view["gates_passed"]),
        "per_fold_all_ok": bool(primary_view["per_fold_all_ok"]),
        "notes": [
            "#1–#3 为逐折布尔字段（逐折列示），其聚合口径由 #4（≥8/10）承载；"
            "passed 按预注册 §5.3 字面「10 条全过」计算，gates_passed 只统计 #4–#9。",
            "#10 因果性由固定 4 个 unittest 模块承载，脚本逐个实际运行；"
            "未传 --causality-verified 或任一模块失败时恒为未通过。",
            "#7/#8/#9 取自邻域阈值网格（590…610，band=5，主阈值 600）；"
            "v2 禁止回退 18 点主回测网格。",
            "执行状态门禁 formal_execution_gate_passed 恒 False；"
            "账面 NAV 收益不等于真实税后收益。",
        ],
    }

    print("\n" + "=" * 88)
    print(f"v2 判据（分母 {len(FOLD_NAMES_V2)} 折，阈值 {MIN_PASS_FOLDS_V2}/{len(FOLD_NAMES_V2)}；"
          f"来源=neighborhood 显式阈值网格）")
    for item in primary_view["criteria"]:
        mark = "PASS" if item["ok"] else "FAIL"
        if item["kind"] == "per_fold" and isinstance(item["detail"], dict):
            passed_folds = [name for name, flag in item["detail"].items() if flag]
            detail = f"{len(passed_folds)}/{len(item['detail'])} 折"
        elif item["detail"] is None:
            # #8 在有效折不齐时正式均值为 None（undefined），不得打印成 "None"。
            detail = "undefined"
        else:
            detail = item["detail"]
        print(f"  #{item['id']:<2} [{mark}] {item['name']}：{detail}")
    missing = primary_view["missing_folds"]
    if missing:
        print(f"  注意：缺 {len(missing)} 折 backtest.json {missing}，结论不完整")

    print("\n[#10 因果性证据]")
    for module, item in causality["modules"].items():
        mark = "OK" if item["ok"] else "FAILED"
        print(f"  [{mark}] {module}（Ran {item['tests_run']} tests, rc={item['returncode']}）")
    if causality_verified and causality["all_ok"]:
        print("  → 4 个模块全部通过，--causality-verified 置位有效")
    elif causality_verified:
        print("  → 存在失败模块，--causality-verified 已拒绝")
    else:
        print("  → 未传 --causality-verified；#10 记为未通过（不影响 #1–#9 展示）")

    print(f"\n总判定 passed={verdict['passed']}（预注册 §5.3：10 条全过才为 True；"
          f"#4–#9 门禁={'全过' if verdict['gates_passed'] else '未全过'}）")
    print(f"指纹：prereg_sha256={prereg_sha}，源文件 {len(SOURCE_FINGERPRINT_FILES)} 个已记录")

    _write_json(bt_root / "verdict.json", verdict)
    print(f"已写入 {bt_root / 'verdict.json'}")
    return verdict


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def stage_status(*, train_root: Path | None = None,
                 infer_root: Path | None = None,
                 bt_root: Path | None = None,
                 neighborhood_root: Path | None = None,
                 continuous_root: Path | None = None,
                 selection_path: Path = DEFAULT_CAP_SELECTION,
                 seed: int = 42,
                 train_protocol: str | None = None) -> dict[str, Any]:
    """只读扫描各阶段完成度；空目录下返回全 0 而不抛异常。"""
    protocol = _check_protocol(train_protocol)
    roots = resolve_roots(
        protocol, train_root=train_root, infer_root=infer_root, bt_root=bt_root,
        neighborhood_root=neighborhood_root, continuous_root=continuous_root)
    train_root = roots["train"]
    infer_root = roots["infer"]
    bt_root = roots["backtest"]
    neighborhood_root = roots["neighborhood"]
    continuous_root = roots["continuous"]
    selection_path = Path(selection_path)

    def _names(root: Path, *markers: str) -> list[str]:
        return [name for name in FOLD_NAMES_V2
                if all((root / name / marker).is_file() for marker in markers)]

    train_done = [name for name in FOLD_NAMES_V2
                  if (train_root / name / f"run_s{seed}" / "run_identity.json").is_file()]
    infer_done = _names(infer_root, "preds.npz", "preds_meta.json")
    bt_done = _names(bt_root, "backtest.json")
    nb_done = _names(neighborhood_root, "backtest.json")
    continuous_done = (continuous_root / "continuous_account.json").is_file()
    summary_done = (bt_root / "summary.json").is_file()
    verdict_done = (bt_root / "verdict.json").is_file()

    # 只读状态同样做身份核验：已存在的各阶段产物必须与请求协议一致，
    # 否则状态报告会把 half_year 产物当成 expanding 产物来统计。
    for name in train_done:
        assert_protocol_matches_run_identity(
            train_root / name / f"run_s{seed}" / "run_identity.json",
            protocol, fold_set="v2")
    for name in infer_done:
        assert_preds_meta_protocol(
            infer_root / name / "preds_meta.json", protocol,
            train_root=train_root, fold_set="v2")
    for root, names in ((bt_root, bt_done), (neighborhood_root, nb_done)):
        for name in names:
            assert_fold_artifact_protocol(
                root / name / "backtest.json", protocol, fold_set="v2",
                run_identity_path=(train_root / name / f"run_s{seed}"
                                   / "run_identity.json"))
    if continuous_done:
        assert_continuous_artifact_protocol(
            continuous_root / "continuous_account.json", protocol, fold_set="v2",
            preds_root=infer_root)

    selected_label = None
    decided = False
    pending_path = selection_path.with_name(
        f"{selection_path.stem}.pending{selection_path.suffix or '.json'}")
    if selection_path.is_file():
        try:
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            decided = bool(selection.get("decided"))
            selected_label = selection.get("selected_cap_label")
        except (json.JSONDecodeError, OSError):
            decided = False

    status = {
        "train_protocol": protocol,
        "roots": {key: str(value) for key, value in roots.items()},
        "cap_selection": {"path": str(selection_path), "exists": selection_path.is_file(),
                          "decided": decided, "selected_cap_label": selected_label,
                          "pending_path": str(pending_path),
                          "pending_exists": pending_path.is_file()},
        "train": {"done": train_done, "count": len(train_done), "total": len(FOLD_NAMES_V2),
                  "fingerprint": _stage_fingerprint_status(train_root)},
        "infer": {"done": infer_done, "count": len(infer_done), "total": len(FOLD_NAMES_V2),
                  "fingerprint": _stage_fingerprint_status(infer_root)},
        "backtest": {"done": bt_done, "count": len(bt_done), "total": len(FOLD_NAMES_V2),
                     "fingerprint": _stage_fingerprint_status(bt_root)},
        "neighborhood": {"done": nb_done, "count": len(nb_done), "total": len(FOLD_NAMES_V2),
                         "fingerprint": _stage_fingerprint_status(neighborhood_root)},
        "continuous": {"done": continuous_done,
                       "fingerprint": _stage_fingerprint_status(continuous_root)},
        "summary": {"summary_json": summary_done, "verdict_json": verdict_done},
    }

    print("=" * 104)
    print(f"{'阶段':<12} {'完成度':<10} {'训练链':<12} {'评估链':<12} 说明")
    print("-" * 104)
    if decided:
        cap_state = "已定选"
    elif pending_path.is_file():
        cap_state = "未定选(pending)"
    elif selection_path.is_file():
        cap_state = "未定选"
    else:
        cap_state = "未运行"
    print(f"{'cap 选择':<12} {cap_state:<10} {'-':<12} {'-':<12} selected={selected_label}")
    for key, label in (("train", "训练"), ("infer", "完整日历推理"),
                       ("backtest", "10 折回测"), ("neighborhood", "邻域扫描"),
                       ("continuous", "连续账户")):
        item = status[key]
        fp = item["fingerprint"]
        if key == "continuous":
            print(f"{label:<12} {('完成' if item['done'] else '未完成'):<10} "
                  f"{fp['train_label']:<12} {fp['eval_label']:<12}")
            continue
        missing = [name for name in FOLD_NAMES_V2 if name not in item["done"]]
        print(f"{label:<12} {item['count']}/{item['total']:<9} "
              f"{fp['train_label']:<12} {fp['eval_label']:<12} "
              f"缺 {missing if missing else '无'}")
    print(f"{'判据汇总':<12} {('完成' if summary_done else '未生成'):<10} "
          f"{'-':<12} {'-':<12} verdict.json={'有' if verdict_done else '无'}")
    if decided:
        print(f"\n下一步：python -m scripts.research.v2_pipeline train --cap {selected_label}")
    else:
        print("\n下一步：先完成 cap_probe（F1 选参 + F10 诊断）三档训练，再跑 select-cap")
    return status


# --------------------------------------------------------------------------- #
# all
# --------------------------------------------------------------------------- #
def _load_selection(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def run_all(*, seed: int = 42, num_workers: int = 2, dry_run: bool = False,
            with_st_filter: bool = False,
            selection_path: Path = DEFAULT_CAP_SELECTION,
            cap_probe_root: Path = DEFAULT_CAP_PROBE_ROOT,
            window_counts_dir: Path = DEFAULT_WINDOW_COUNTS_DIR,
            train_root: Path | None = None,
            infer_root: Path | None = None,
            bt_root: Path | None = None,
            continuous_root: Path | None = None,
            neighborhood_root: Path | None = None,
            causality_verified: bool = False,
            train_protocol: str | None = None) -> int:
    """按选 cap → 训练 → 推理 → 回测 → 连续账户 → 邻域 → 汇总顺序执行。"""
    protocol = _check_protocol(train_protocol)
    roots = resolve_roots(
        protocol, train_root=train_root, infer_root=infer_root, bt_root=bt_root,
        continuous_root=continuous_root, neighborhood_root=neighborhood_root)
    train_root = roots["train"]
    infer_root = roots["infer"]
    bt_root = roots["backtest"]
    continuous_root = roots["continuous"]
    neighborhood_root = roots["neighborhood"]
    selection = _load_selection(Path(selection_path))
    if selection is None or not selection.get("decided"):
        selection = select_cap(
            cap_probe_root=cap_probe_root, window_counts_dir=window_counts_dir,
            seed=seed, selection_path=selection_path, dry_run=dry_run)
    if not selection.get("decided"):
        print("\n[all] 尚未定选 cap：请先完成 cap_probe（F1 选参 + F10 诊断）三档训练并跑 "
              "select-cap（或显式传 --cap 走单阶段命令）。", file=sys.stderr)
        return 2
    cap = selection.get("selected_cap")
    print(f"\n[all] 使用 cap={selection.get('selected_cap_label')}")

    if not dry_run:
        _write_stage_fingerprint(train_root, "train", cap=_cap_label(cap),
                                 seed=seed, folds=list(FOLD_NAMES_V2))
        _write_stage_fingerprint(infer_root, "infer", seed=seed,
                                 folds=list(FOLD_NAMES_V2), old_root=str(train_root))
        _write_stage_fingerprint(backtest_root(with_st_filter, bt_root), "backtest",
                                 folds=list(FOLD_NAMES_V2),
                                 with_st_filter=with_st_filter,
                                 preds_root=str(infer_root))
        _write_stage_fingerprint(continuous_root, "continuous",
                                 folds=list(FOLD_NAMES_V2), preds_root=str(infer_root))
        _write_stage_fingerprint(neighborhood_root, "neighborhood",
                                 folds=list(FOLD_NAMES_V2),
                                 thresholds=list(NEIGHBORHOOD_THRESHOLDS),
                                 band=NEIGHBORHOOD_BAND,
                                 primary=NEIGHBORHOOD_PRIMARY)

    run_train(cap=cap, seed=seed, num_workers=num_workers, out_root=train_root,
              dry_run=dry_run, train_protocol=protocol)
    run_infer(seed=seed, old_root=train_root, out_root=infer_root, dry_run=dry_run,
              train_protocol=protocol)
    run_backtest(preds_root=infer_root,
                 out_root=backtest_root(with_st_filter, bt_root),
                 with_st_filter=with_st_filter, dry_run=dry_run,
                 train_protocol=protocol)
    run_continuous(preds_root=infer_root, out_root=continuous_root, dry_run=dry_run,
                   train_protocol=protocol)
    run_neighborhood(preds_root=infer_root, out_root=neighborhood_root, dry_run=dry_run,
                     train_protocol=protocol)
    run_summary(bt_root=backtest_root(with_st_filter, bt_root),
                neighborhood_root=neighborhood_root,
                causality_verified=causality_verified, dry_run=dry_run,
                train_protocol=protocol)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=42, help="全局随机种子（默认 42）")
    p.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                   help="训练窗协议：expanding（默认，历史口径）/ half_year"
                        "（半年训练窗；产物根整体切到 logs/walkforward_v2_halfyear*）")
    p.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不实际运行")


def _add_folds(p: argparse.ArgumentParser) -> None:
    p.add_argument("--folds", nargs="+", default=None,
                   help=f"折列表；默认全部 {list(FOLD_NAMES_V2)}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="v2 协议全流程编排（预注册 docs/research/walkforward_prereg_v2_20261109.md）")
    sub = p.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select-cap", help="按预注册 §4.4 选 cap（只用 F1 val，F10 仅诊断）")
    sel.add_argument("--cap-probe-root", default=str(DEFAULT_CAP_PROBE_ROOT))
    sel.add_argument("--window-counts-dir", default=str(DEFAULT_WINDOW_COUNTS_DIR))
    sel.add_argument("--epoch-budget", type=int, default=DEFAULT_EPOCH_BUDGET)
    sel.add_argument("--budget-hours", type=float, default=DEFAULT_BUDGET_HOURS)
    sel.add_argument("--out", default=str(DEFAULT_CAP_SELECTION))
    sel.add_argument("--prereg", default=str(PREREG_PATH),
                     help="预注册文件路径；结束时校验其口径与脚本一致")
    _add_common(sel)

    tr = sub.add_parser("train", help="逐折串行训练（run_identity.json 存在即跳过）")
    tr.add_argument("--cap", default=None,
                    help="cap（250/500/none）；缺省从 logs/v2_cap_selection.json 取选定值")
    tr.add_argument("--num-workers", type=int, default=2)
    tr.add_argument("--out-root", default=None,
                    help="缺省按 --train_protocol 取（expanding=logs/walkforward_v2，"
                         "half_year=logs/walkforward_v2_halfyear）")
    tr.add_argument("--selection", default=str(DEFAULT_CAP_SELECTION))
    tr.add_argument("--batch-size", type=int, default=1024)
    tr.add_argument("--lr", type=float, default=1.2e-3)
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--patience", type=int, default=None)
    tr.add_argument("--min-free-gb", type=float, default=4.0)
    _add_folds(tr)
    _add_common(tr)

    inf = sub.add_parser("infer", help="完整日历推理（preds+meta 齐备即跳过）")
    inf.add_argument("--old-root", default=None, help="缺省按 --train_protocol 取训练产物根")
    inf.add_argument("--out-root", default=None, help="缺省按 --train_protocol 取完整日历产物根")
    inf.add_argument("--batch-size", type=int, default=1024)
    inf.add_argument("--num-workers", type=int, default=0)
    _add_folds(inf)
    _add_common(inf)

    bt = sub.add_parser("backtest", help="逐折回测（backtest.json 存在即跳过）")
    bt.add_argument("--preds-root", default=None, help="缺省按 --train_protocol 取完整日历产物根")
    bt.add_argument("--out-root", default=None,
                    help="显式产物根；缺省按 --with-st-filter 取主口径/ST 口径独立目录")
    bt.add_argument("--with-st-filter", action="store_true",
                    help="开启策略层 ST 过滤，结果写 walkforward_v2_fullcalendar_bt_stfilter")
    _add_folds(bt)
    _add_common(bt)

    cont = sub.add_parser("continuous", help="连续账户（折间不重置资金）")
    cont.add_argument("--preds-root", default=None, help="缺省按 --train_protocol 取完整日历产物根")
    cont.add_argument("--out-root", default=None, help="缺省按 --train_protocol 取连续账户产物根")
    _add_folds(cont)
    _add_common(cont)

    nb = sub.add_parser("neighborhood", help="网格 2：阈值局部邻域")
    nb.add_argument("--preds-root", default=None, help="缺省按 --train_protocol 取完整日历产物根")
    nb.add_argument("--out-root", default=None, help="缺省按 --train_protocol 取邻域产物根")
    _add_folds(nb)
    _add_common(nb)

    sm = sub.add_parser("summary", help="判据汇总与 #1–#10 打印")
    sm.add_argument("--bt-root", default=None, help="缺省按 --train_protocol 取回测产物根")
    sm.add_argument("--neighborhood-root", default=None, help="缺省按 --train_protocol 取邻域产物根")
    sm.add_argument("--causality-verified", action="store_true",
                    help="#10 置位；脚本会实际运行固定 4 个因果性用例，任一失败即拒绝")
    _add_common(sm)

    st = sub.add_parser("status", help="只读打印各阶段完成度")
    st.add_argument("--train-root", default=None, help="缺省按 --train_protocol 取")
    st.add_argument("--infer-root", default=None, help="缺省按 --train_protocol 取")
    st.add_argument("--bt-root", default=None, help="缺省按 --train_protocol 取")
    st.add_argument("--neighborhood-root", default=None, help="缺省按 --train_protocol 取")
    st.add_argument("--continuous-root", default=None, help="缺省按 --train_protocol 取")
    st.add_argument("--selection", default=str(DEFAULT_CAP_SELECTION))
    st.add_argument("--seed", type=int, default=42)
    st.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                    help="训练窗协议：expanding（默认）/ half_year（扫描 logs/walkforward_v2_halfyear*）")

    al = sub.add_parser("all", help="全流程顺序执行；cap 未定选则立即退出")
    al.add_argument("--num-workers", type=int, default=2)
    al.add_argument("--with-st-filter", action="store_true")
    al.add_argument("--selection", default=str(DEFAULT_CAP_SELECTION))
    al.add_argument("--cap-probe-root", default=str(DEFAULT_CAP_PROBE_ROOT))
    al.add_argument("--window-counts-dir", default=str(DEFAULT_WINDOW_COUNTS_DIR))
    al.add_argument("--train-root", default=None, help="缺省按 --train_protocol 取")
    al.add_argument("--infer-root", default=None, help="缺省按 --train_protocol 取")
    al.add_argument("--bt-root", default=None, help="缺省按 --train_protocol 取")
    al.add_argument("--continuous-root", default=None, help="缺省按 --train_protocol 取")
    al.add_argument("--neighborhood-root", default=None, help="缺省按 --train_protocol 取")
    al.add_argument("--causality-verified", action="store_true")
    _add_common(al)

    return p


def _resolve_cap_arg(args: argparse.Namespace) -> int | None:
    if args.cap is not None:
        return _parse_cap(args.cap)
    selection = _load_selection(Path(args.selection))
    if selection is None or not selection.get("decided"):
        raise SystemExit(
            "未提供 --cap，且 logs/v2_cap_selection.json 尚未定选；"
            "请先完成 cap_probe 并跑 select-cap")
    return selection.get("selected_cap")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "select-cap":
        select_cap(cap_probe_root=Path(args.cap_probe_root),
                   window_counts_dir=Path(args.window_counts_dir),
                   seed=args.seed, epoch_budget=args.epoch_budget,
                   budget_hours=args.budget_hours,
                   selection_path=Path(args.out), prereg_path=Path(args.prereg),
                   dry_run=args.dry_run)
        return 0

    if args.command == "train":
        cap = _resolve_cap_arg(args)
        out_root = _optional_path(args.out_root)
        if not args.dry_run:
            _write_stage_fingerprint(
                resolve_roots(args.train_protocol, train_root=out_root)["train"],
                "train", cap=_cap_label(cap), seed=args.seed,
                folds=args.folds or list(FOLD_NAMES_V2))
        run_train(cap=cap, seed=args.seed, folds=args.folds,
                  num_workers=args.num_workers, out_root=out_root,
                  batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
                  patience=args.patience, min_free_gb=args.min_free_gb,
                  dry_run=args.dry_run, train_protocol=args.train_protocol)
        return 0

    if args.command == "infer":
        old_root = _optional_path(args.old_root)
        out_root = _optional_path(args.out_root)
        if not args.dry_run:
            roots = resolve_roots(args.train_protocol, train_root=old_root,
                                  infer_root=out_root)
            _write_stage_fingerprint(roots["infer"], "infer", seed=args.seed,
                                     folds=args.folds or list(FOLD_NAMES_V2),
                                     old_root=str(roots["train"]))
        run_infer(seed=args.seed, folds=args.folds, old_root=old_root,
                  out_root=out_root, batch_size=args.batch_size,
                  num_workers=args.num_workers, dry_run=args.dry_run,
                  train_protocol=args.train_protocol)
        return 0

    if args.command == "backtest":
        out_root = _optional_path(args.out_root)
        preds_root = _optional_path(args.preds_root)
        if not args.dry_run:
            roots = resolve_roots(args.train_protocol, infer_root=preds_root,
                                  bt_root=out_root)
            _write_stage_fingerprint(backtest_root(args.with_st_filter, roots["backtest"]),
                                     "backtest",
                                     folds=args.folds or list(FOLD_NAMES_V2),
                                     with_st_filter=args.with_st_filter,
                                     preds_root=str(roots["infer"]))
        run_backtest(folds=args.folds, preds_root=preds_root,
                     out_root=out_root,
                     with_st_filter=args.with_st_filter, dry_run=args.dry_run,
                     train_protocol=args.train_protocol)
        return 0

    if args.command == "continuous":
        out_root = _optional_path(args.out_root)
        preds_root = _optional_path(args.preds_root)
        if not args.dry_run:
            roots = resolve_roots(args.train_protocol, infer_root=preds_root,
                                  continuous_root=out_root)
            _write_stage_fingerprint(roots["continuous"], "continuous",
                                     folds=args.folds or list(FOLD_NAMES_V2),
                                     preds_root=str(roots["infer"]))
        run_continuous(folds=args.folds, preds_root=preds_root,
                       out_root=out_root, dry_run=args.dry_run,
                       train_protocol=args.train_protocol)
        return 0

    if args.command == "neighborhood":
        out_root = _optional_path(args.out_root)
        preds_root = _optional_path(args.preds_root)
        if not args.dry_run:
            roots = resolve_roots(args.train_protocol, infer_root=preds_root,
                                  neighborhood_root=out_root)
            _write_stage_fingerprint(roots["neighborhood"], "neighborhood",
                                     folds=args.folds or list(FOLD_NAMES_V2),
                                     thresholds=list(NEIGHBORHOOD_THRESHOLDS),
                                     band=NEIGHBORHOOD_BAND,
                                     primary=NEIGHBORHOOD_PRIMARY)
        run_neighborhood(folds=args.folds, preds_root=preds_root,
                         out_root=out_root, dry_run=args.dry_run,
                         train_protocol=args.train_protocol)
        return 0

    if args.command == "summary":
        verdict = run_summary(bt_root=_optional_path(args.bt_root),
                              neighborhood_root=_optional_path(args.neighborhood_root),
                              causality_verified=args.causality_verified,
                              dry_run=args.dry_run,
                              train_protocol=args.train_protocol)
        # 无产物/邻域不齐时 run_summary 返回 None：非零退出，区分「没算」与「算了未过」。
        return 0 if (verdict is not None or args.dry_run) else 2

    if args.command == "status":
        stage_status(train_root=_optional_path(args.train_root),
                     infer_root=_optional_path(args.infer_root),
                     bt_root=_optional_path(args.bt_root),
                     neighborhood_root=_optional_path(args.neighborhood_root),
                     continuous_root=_optional_path(args.continuous_root),
                     selection_path=Path(args.selection), seed=args.seed,
                     train_protocol=args.train_protocol)
        return 0

    if args.command == "all":
        return run_all(seed=args.seed, num_workers=args.num_workers,
                       dry_run=args.dry_run, with_st_filter=args.with_st_filter,
                       selection_path=Path(args.selection),
                       cap_probe_root=Path(args.cap_probe_root),
                       window_counts_dir=Path(args.window_counts_dir),
                       train_root=_optional_path(args.train_root),
                       infer_root=_optional_path(args.infer_root),
                       bt_root=_optional_path(args.bt_root),
                       continuous_root=_optional_path(args.continuous_root),
                       neighborhood_root=_optional_path(args.neighborhood_root),
                       causality_verified=args.causality_verified,
                       train_protocol=args.train_protocol)

    raise SystemExit(f"未知子命令 {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
