"""源码 + 依赖指纹快照：单个 ``git_head`` 无法重建一次跑批的全部代码状态。

训练/评估产物需要可复现证据，而 ``git_head`` 只能定位到提交点：工作区可能有
未提交改动、数据/模型/训练脚本可能被就地修改、依赖版本也可能漂移。本模块对
**一组固定文件**逐文件取 sha256，并记录 Python / 依赖 / GPU 环境，落盘为
``source_fingerprint.json``，供事后 ``verify_fingerprint`` 重算比对。

产物结构（``fingerprint_version=v1``）::

    {
      "fingerprint_version": "v1",
      "generated_at": "ISO8601",
      "git_head": "...",
      "git_dirty": true,
      "root": "<快照根目录绝对值>",
      "files": {"<path>": "<sha256 或 missing>"},
      "env": {...},
      "extra": {...}
    }

``root`` 只为让快照自解释重算基准；其优先级低于 ``verify_fingerprint(root=...)``
显式参数。缺失文件记为 ``"missing"`` 而非抛错，避免快照因单文件缺失整体失败。

用法：
  uv run --project . python -c "from scripts.research.run_fingerprint import \
collect_source_fingerprints as c; print(c('.'))"
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "EVAL_DEPENDENCY_FILES",
    "FINGERPRINT_VERSION",
    "FROZEN_PATH_PREFIXES",
    "REPO_ROOT",
    "SOURCE_FILES",
    "TRAIN_DEPENDENCY_FILES",
    "FrozenPathWriteError",
    "assert_writable",
    "collect_env_fingerprint",
    "collect_source_fingerprints",
    "diff_fingerprint",
    "is_frozen_path",
    "verify_fingerprint",
    "write_fingerprint",
]

FINGERPRINT_VERSION = "v1"

REPO_ROOT = Path(__file__).resolve().parents[2]

# 冻结产物路径前缀（写保护）：任何写入必须显式 allow_frozen=True 才放行。
# 冻结目录的证据价值来自「字节级不变」，一次误覆盖就不可复原（D0 summary.json
# 曾被 walkforward_eval --summary 覆盖），因此写保护必须由代码强制，而不是靠提醒。
FROZEN_PATH_PREFIXES: tuple[str, ...] = (
    "logs/walkforward_d0",
    "logs/walkforward_d0_fullcalendar",
    "logs/walkforward_d0_fullcalendar_bt",
    "logs/walkforward_d0_continuous_fullcalendar",
    "logs/KEEP",
)


class FrozenPathWriteError(RuntimeError):
    """试图写入冻结产物路径。"""


def _frozen_prefix_of(normalized: str) -> str | None:
    """返回 ``normalized`` 命中的冻结前缀；边界按路径段判断，避免前缀误匹配。

    ``logs/walkforward_d0`` 不得误伤 ``logs/walkforward_d0x``：命中位置必须位于
    字符串开头或 ``/`` 之后，且前缀末尾必须是字符串结尾或 ``/``。
    """
    for prefix in FROZEN_PATH_PREFIXES:
        start = 0
        while True:
            index = normalized.find(prefix, start)
            if index < 0:
                break
            end = index + len(prefix)
            before_ok = index == 0 or normalized[index - 1] == "/"
            after_ok = end == len(normalized) or normalized[end] == "/"
            if before_ok and after_ok:
                return prefix
            start = index + 1
    return None


def is_frozen_path(path: str | Path) -> bool:
    """目标路径是否落在冻结产物前缀下（仅判断，不抛错）。

    同时检查原始路径与解析后的绝对路径，避免 ``logs/x/../logs/walkforward_d0``
    这类相对路径绕过字符串前缀判定。
    """
    target = Path(path)
    if _frozen_prefix_of(target.as_posix()) is not None:
        return True
    return _frozen_prefix_of(target.resolve().as_posix()) is not None


def assert_writable(path: str | Path, *, allow_frozen: bool = False) -> Path:
    """若目标路径落在 ``FROZEN_PATH_PREFIXES`` 下且未显式 ``allow_frozen``，raise。

    冻结产物只读：确需重算请用临时 out-root，而不是覆盖冻结目录。
    """
    target = Path(path)
    prefix = (_frozen_prefix_of(target.as_posix())
              or _frozen_prefix_of(target.resolve().as_posix()))
    if prefix is not None and not allow_frozen:
        raise FrozenPathWriteError(
            f"冻结产物只读：{target} 落在 {prefix}/ 下，禁止写入；"
            f"如需重算请用临时 out-root（或显式 allow_frozen=True）。")
    return target

# 固定文件清单：覆盖折表、训练、推理、回测、数据管线、模型、损失、训练器与全局配置。
# 单 git_head 无法重建，必须逐文件锁定；缺文件记 "missing" 而非抛错。
#
# 清单按依赖角色分两组，便于把「训练产物失效」与「评估产物失效」分开判定：
# - ``TRAIN_DEPENDENCY_FILES``：``walkforward_train.py`` 的直接/间接 import 闭包，
#   这些文件变化会让 checkpoint 不再可由本清单重建；
# - ``EVAL_DEPENDENCY_FILES``：不参与训练、但影响推理/回测/汇总结果的编排与适配层。
# 两组无交集，``SOURCE_FILES`` 为二者的去重拼接（顺序：训练链在前）。
TRAIN_DEPENDENCY_FILES: tuple[str, ...] = (
    "scripts/research/walkforward_train.py",
    "scripts/research/walkforward_folds.py",
    "scripts/research/walkforward_folds_v2.py",
    "scripts/research/walkforward_sample_counts.py",
    "train.py",
    "data/reader.py",
    "data/dataset.py",
    "data/cached_dataset.py",
    "data/feature_cache.py",
    "data/transform_kernel.py",
    "data/scaler.py",
    "data/schema.py",
    "data/labels.py",
    "data/cs_mkt.py",
    "models/cnn_transformer/model.py",
    "models/cnn_transformer/config.py",
    "criterion/emd_loss.py",
    "training/trainer.py",
    "training/early_stopping.py",
    "training/factory.py",
    "training/batch.py",
    "training/checkpoint.py",
    "config/defaults.py",
)
EVAL_DEPENDENCY_FILES: tuple[str, ...] = (
    "scripts/research/walkforward_eval.py",
    "scripts/research/walkforward_fullcalendar.py",
    "scripts/research/walkforward_continuous.py",
    "scripts/research/v2_pipeline.py",
    "scripts/research/run_fingerprint.py",
    "backtest/cnn_adapter/st_filter.py",
)
# 去重拼接（两组成员不重叠，保持训练链在前、评估链在后的稳定顺序）。
SOURCE_FILES: tuple[str, ...] = tuple(
    dict.fromkeys(TRAIN_DEPENDENCY_FILES + EVAL_DEPENDENCY_FILES))

_MISSING = "missing"


def _sha256_file(path: Path) -> str | None:
    """文件 sha256；不存在返回 None（缺失由调用方显式标记，不静默省略）。"""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(root: Path) -> tuple[str | None, bool | None]:
    """返回 (HEAD sha, 是否有未提交改动)；非 git 仓库或 git 不可用时返回 (None, None)。"""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root),
            capture_output=True, text=True, check=True, timeout=10)
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(root),
            capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None, None
    head_sha = head.stdout.strip() or None
    dirty = bool(status.stdout.strip())
    return head_sha, dirty


def _module_version(name: str) -> str | None:
    """依赖版本；导入失败返回 None（探测失败不得阻断指纹快照）。"""
    try:
        module = importlib.import_module(name)
    except Exception:  # noqa: BLE001 - 依赖探测失败不应阻断指纹快照
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def collect_source_fingerprints(root: str | Path = ".") -> dict[str, str]:
    """对固定文件清单逐文件取 sha256；缺失文件记 ``"missing"``。"""
    base = Path(root)
    fingerprints: dict[str, str] = {}
    for relative in SOURCE_FILES:
        digest = _sha256_file(base / relative)
        fingerprints[relative] = digest if digest is not None else _MISSING
    return fingerprints


def _torch_env() -> dict[str, Any]:
    """torch / CUDA / GPU 信息；torch 不可用时全为 None。"""
    info: dict[str, Any] = {
        "torch": _module_version("torch"),
        "cuda_available": None,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
    }
    try:
        import torch
    except Exception:  # noqa: BLE001 - 依赖探测失败不应阻断指纹快照
        return info
    info["torch"] = str(getattr(torch, "__version__", None))
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_version"] = (
        str(torch.version.cuda) if getattr(torch.version, "cuda", None) else None)
    if info["cuda_available"]:
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            info["gpu_total_memory_gb"] = round(total_bytes / (1024 ** 3), 3)
        except Exception:  # noqa: BLE001 - 设备查询失败只降级为 None
            info["gpu_name"] = None
            info["gpu_total_memory_gb"] = None
    return info


def collect_env_fingerprint() -> dict[str, Any]:
    """Python / 依赖版本 + GPU 名与显存总量。"""
    payload: dict[str, Any] = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": _module_version("numpy"),
        "pandas": _module_version("pandas"),
        "pyarrow": _module_version("pyarrow"),
    }
    payload.update(_torch_env())
    return payload


def write_fingerprint(out_dir: str | Path, *, extra: dict | None = None,
                      root: str | Path | None = None,
                      allow_frozen: bool = False) -> Path:
    """写 ``<out_dir>/source_fingerprint.json`` 并返回路径。

    ``root`` 为快照的取文件基准目录（默认仓库根）；``extra`` 原样内嵌到顶层
    ``extra`` 字段，供调用方记录 stage / cap / seed 等上下文。

    ``out_dir`` 落在冻结前缀下时 raise（``allow_frozen=True`` 才放行）——指纹文件
    同样属于产物，写进冻结目录会改变该目录的字节状态。
    """
    base = Path(root) if root is not None else REPO_ROOT
    out = assert_writable(out_dir, allow_frozen=allow_frozen)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "source_fingerprint.json"
    git_head, git_dirty = _git_state(base)
    payload: dict[str, Any] = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "root": str(base.resolve()),
        "files": collect_source_fingerprints(base),
        "env": collect_env_fingerprint(),
        "extra": dict(extra or {}),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def verify_fingerprint(path: str | Path, *,
                       root: str | Path | None = None) -> tuple[bool, list[str]]:
    """重算快照内的文件 sha256 并与记录比对。

    返回 ``(是否全部一致, 不一致文件相对路径列表)``。重算基准优先级：
    显式 ``root`` > 快照 ``root`` 字段 > 仓库根。只比对快照里已记录的文件，
    因此清单升级不会把旧快照误判为不一致。
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = payload.get("files") or {}
    if root is not None:
        base = Path(root)
    elif payload.get("root"):
        base = Path(payload["root"])
    else:
        base = REPO_ROOT
    mismatched: list[str] = []
    for relative, expected in recorded.items():
        digest = _sha256_file(base / relative)
        current = digest if digest is not None else _MISSING
        if current != expected:
            mismatched.append(relative)
    return (not mismatched, sorted(mismatched))


def diff_fingerprint(path: str | Path, *,
                     root: str | Path | None = None) -> dict[str, Any]:
    """比对指纹与当前文件，按训练链/评估链分组返回漂移。

    只比对快照里已记录的文件（与 ``verify_fingerprint`` 同口径），因此清单升级
    不会把旧快照整体判为漂移。未登记在 ``SOURCE_FILES`` 中的历史文件按评估链计。

    返回 ``{"train_drift": [...], "eval_drift": [...], "missing": [...],
    "train_clean": bool, "eval_clean": bool}``：``train_drift`` / ``eval_drift``
    是分组后的不一致相对路径（``missing`` 是其中当前磁盘已不存在的文件）。
    ``root`` 缺省回退快照 ``root`` 字段，再回退仓库根。
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = payload.get("files") or {}
    base = Path(root) if root is not None else (
        Path(payload["root"]) if payload.get("root") else REPO_ROOT)
    train_set = set(TRAIN_DEPENDENCY_FILES)
    train_drift: list[str] = []
    eval_drift: list[str] = []
    missing: list[str] = []
    for relative, expected in recorded.items():
        digest = _sha256_file(base / relative)
        if digest is None:
            missing.append(relative)
        current = digest if digest is not None else _MISSING
        if current == expected:
            continue
        if relative in train_set:
            train_drift.append(relative)
        else:
            eval_drift.append(relative)
    return {
        "train_drift": sorted(train_drift),
        "eval_drift": sorted(eval_drift),
        "missing": sorted(missing),
        "train_clean": not train_drift,
        "eval_clean": not eval_drift,
    }
