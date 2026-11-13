"""训练协议身份校验：写路径拒绝保护 + 产物身份溯源（fail-closed）。

为什么需要：``expanding`` 与 ``half_year`` 的折表 ``val``/``test`` 窗完全相同，只有
``train_start`` 不同。评估/回测/汇总只消费 ``test`` 窗，协议漏传时程序「跑得通」，
却会把 half_year 产物按 expanding 折表解释（或反之），静默产出错误的身份标签。

三类校验：

1. **写路径**（``assert_out_root_writable`` / ``assert_run_dir_identity``）：
   写入前拒绝跨协议覆写既有产物、拒绝写入无身份的未知非空目录。
2. **读身份**（``assert_protocol_matches_artifact`` /
   ``assert_protocol_matches_run_identity`` / ``assert_fold_artifact_protocol``）：
   请求协议必须与已落盘产物的训练身份一致。
3. **溯源优先级**：``run_identity.json`` 的 ``train_protocol`` + ``fold`` +
   ``train_window`` 三元组是**唯一权威**。``backtest.json`` 的 ``train_protocol``
   只是 CLI 写入的自描述，单独不可作为历史产物凭据；它必须与 ``fold`` 里记录的
   窗口（可核内容）一致，否则视为自相矛盾。

历史兼容凭据（只说明窗口身份，不证明代码版本等价）：

- ``run_identity.json`` 显式 ``train_protocol == "expanding"``；或
- 无该字段时：``fold_set`` 已知 + 完整 ``fold`` 窗 + ``train_start`` 等于该折集的
  expanding 起点（v2 ``2015-07-01``、d0 ``2013-01-01``）+ ``train_window`` 自洽。

既不是 expanding 窗口也不是 half_year 窗口、或 ``fold_set`` 无法确定 → raise。

无任何身份字段时唯一允许的兜底是「路径落在 :data:`LEGACY_EXPANDING_ROOTS` 白名单
登记的根目录下」；目录名以 ``walkforward`` 开头**不构成**凭据，任意自造目录名
一律 raise。显式 ``train_protocol`` 也不能自证：若同一 payload 同时给出 ``fold``
与 ``train_window``，两者的训练窗必须逐字段相等。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.research.walkforward_folds import (
    TRAIN_PROTOCOLS,
    TRAIN_START,
    half_year_train_start,
)
from scripts.research.walkforward_folds_v2 import TRAIN_START_V2

__all__ = [
    "DEFAULT_PROTOCOL",
    "HALF_YEAR_DIR_MARKERS",
    "LEGACY_EXPANDING_ROOTS",
    "PROTOCOL_FIELD",
    "ArtifactIdentity",
    "artifact_protocol",
    "assert_fold_artifact_protocol",
    "assert_continuous_artifact_protocol",
    "assert_out_root_matches_protocol",
    "assert_out_root_writable",
    "assert_preds_meta_protocol",
    "assert_protocol_matches_artifact",
    "assert_protocol_matches_run_identity",
    "assert_protocol_matches_tree",
    "assert_run_dir_identity",
    "identity_protocol",
    "resolve_artifact_identity",
    "resolve_train_identity_from_meta",
]

PROTOCOL_FIELD = "train_protocol"
DEFAULT_PROTOCOL = "expanding"
# 目录名中的 half_year 标识（大小写不敏感匹配）。
HALF_YEAR_DIR_MARKERS: tuple[str, ...] = ("halfyear", "half_year")
# 已登记的 expanding 产物根目录名（小写，精确匹配；只列实际存在且需要兜底的历史根）。
# 不在此白名单内的 ``walkforward*`` 目录一律不构成历史 expanding 凭据。
# 说明：``walkforward_d0`` / ``walkforward_seed123`` 下折级 ``backtest.json`` 记录的
# 是 expanding 折窗（预注册身份），其 ``run_identity.json`` 另有 ``half_year``（D0 已知
# 偏离）。目录兜底只服务于前者这类无身份字段的历史产物，两者的实际协议仍以
# ``run_identity.json`` 为准。
LEGACY_EXPANDING_ROOTS: tuple[str, ...] = (
    "walkforward",                             # d0 早期 expanding
    "walkforward_continuous_fullcalendar",
    "walkforward_d0",
    "walkforward_d0_fullcalendar",
    "walkforward_d0_fullcalendar_bt",
    "walkforward_d0_peakfix",
    "walkforward_seed123",
    "walkforward_seed123_fullcalendar",
    "walkforward_v2",
    "walkforward_v2_continuous_fullcalendar",
    "walkforward_v2_core013_fullcalendar_bt",
    "walkforward_v2_fullcalendar",
    "walkforward_v2_fullcalendar_bt",
    "walkforward_v2_neighborhood",
)
# 各折集的 expanding 训练起点（历史兼容凭据的一部分）。
EXPANDING_TRAIN_START_BY_FOLD_SET: dict[str, str] = {
    "d0": TRAIN_START,
    "v2": TRAIN_START_V2,
}


@dataclass(frozen=True)
class ArtifactIdentity:
    """一次溯源的结果：协议 + 判定依据 + 权威来源路径。"""

    protocol: str
    evidence: str
    source: str


def _normalize_protocol(protocol: str | None) -> str:
    resolved = DEFAULT_PROTOCOL if protocol is None else str(protocol)
    if resolved not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {resolved!r}，可选 {list(TRAIN_PROTOCOLS)}")
    return resolved


def _read_json_object(path: Path) -> Mapping[str, Any] | None:
    """读产物 JSON；文件不存在返回 ``None``（首次生成路径，无身份可比）。"""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"产物身份无法解析（JSON 损坏）：{path}（{exc}）") from exc
    except OSError as exc:
        raise ValueError(f"产物身份无法读取：{path}（{exc}）") from exc
    if not isinstance(payload, Mapping):
        raise TypeError(  # noqa: TRY004
            f"产物身份不是 JSON 对象：{path}（实际 {type(payload).__name__}）")
    return payload


def artifact_protocol(payload: Mapping[str, Any] | None) -> str:
    """只读 ``train_protocol`` 字段（缺字段按 ``expanding``）。

    仅用于**新产物自描述**的快速比对；历史产物溯源必须走 :func:`identity_protocol`。
    """
    if payload is None:
        return DEFAULT_PROTOCOL
    value = payload.get(PROTOCOL_FIELD)
    return DEFAULT_PROTOCOL if value is None else str(value)


def _protocol_from_fold_window(fold_payload: Mapping[str, Any],
                               fold_set: str | None, *, source: str) -> str:
    """从 ``fold`` 记录的窗口反推协议（可核内容，不依赖 CLI 自描述）。

    判定顺序（只看窗口内容，不看目录名）：

    1. ``train_start == half_year_train_start(train_end)`` → ``half_year``；
    2. ``fold_set`` 已知且 ``train_start`` 等于该折集的 expanding 起点 → ``expanding``；
    3. ``fold_set`` 缺失时，``train_start`` 等于某个已知折集的 expanding 起点
       （``2013-01-01`` 对应 d0、``2015-07-01`` 对应 v2）→ ``expanding``；
    4. 其余 → raise（不得兜底成 expanding）。
    """
    train_start = fold_payload.get("train_start")
    train_end = fold_payload.get("train_end")
    if not isinstance(train_start, str) or not isinstance(train_end, str):
        raise TypeError(  # noqa: TRY004
            f"无法溯源训练协议：{source} 的 fold 缺少 train_start/train_end"
            f"（实际 {train_start!r}/{train_end!r}）")
    expected_half_year = half_year_train_start(train_end)
    if train_start == expected_half_year:
        return "half_year"
    if fold_set in EXPANDING_TRAIN_START_BY_FOLD_SET:
        expected_expanding = EXPANDING_TRAIN_START_BY_FOLD_SET[fold_set]
        if train_start == expected_expanding:
            return DEFAULT_PROTOCOL
        raise ValueError(
            f"无法溯源训练协议：{source} 的 train_start={train_start!r} 既不等于 "
            f"{fold_set} 的 expanding 起点 {expected_expanding!r}，也不等于 half_year "
            f"起点 {expected_half_year!r}（train_end={train_end!r}）")
    if train_start in set(EXPANDING_TRAIN_START_BY_FOLD_SET.values()):
        return DEFAULT_PROTOCOL
    raise ValueError(
        f"无法溯源训练协议：{source} 的 fold_set={fold_set!r} 未知，且 "
        f"train_start={train_start!r} 不是任何已知折集的 expanding 起点 "
        f"{sorted(set(EXPANDING_TRAIN_START_BY_FOLD_SET.values()))}，也不是 half_year "
        f"起点 {expected_half_year!r}；拒绝按默认 expanding 解释")


def _check_protocol_consistency(protocol: str, fold_payload: Mapping[str, Any] | None,
                                fold_set: str | None, *, source: str,
                                block: Mapping[str, Any] | None = None,
                                scope: str = "") -> str:
    """显式 ``train_protocol`` 与窗口内容必须自洽；返回协议。

    ``block`` 给出时还会交叉校验其中的 ``train_window`` 与 ``fold`` 训练窗一致。
    """
    if fold_payload is None:
        return protocol
    if block is not None:
        _check_window_matches_fold(block, fold_payload, source=source, scope=scope)
    derived = _protocol_from_fold_window(fold_payload, fold_set, source=source)
    if derived != protocol:
        raise ValueError(
            f"产物身份自相矛盾：{source} 记录 {PROTOCOL_FIELD}={protocol!r}，"
            f"但 fold 窗口（train_start={fold_payload.get('train_start')!r}）对应 "
            f"{derived!r}")
    return protocol


def _locate_relative_identity(candidate: Path, source: str) -> Path | None:
    """定位内嵌的 ``source_run_identity``：绝对路径直接判存在。

    相对路径是写盘时的 cwd 语义，直接按 cwd 命中不稳定（多 worktree 下 cwd 可能有
    同名的另一份训练产物）。这里改为沿产物自身的祖先目录链由近及远查找，使校验
    不依赖调用方 cwd；都找不到则返回 ``None``（无法核验，不是不一致）。
    """
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    artifact = Path(source)
    for ancestor in (artifact.parent, *artifact.parent.parents):
        resolved = ancestor / candidate
        if resolved.is_file():
            return resolved
    return None


def _verify_source_identity_sha(nested: Mapping[str, Any], *, source: str) -> None:
    """若内嵌身份指向的 ``run_identity.json`` 可读，则校验其 sha256。

    找不到源文件时无法核验，此时只把 ``source_run_identity_sha256`` 当作证据字段，
    不做任何弱化推断。
    """
    identity_path = nested.get("source_run_identity")
    recorded_sha = nested.get("source_run_identity_sha256")
    if not isinstance(identity_path, str) or not identity_path:
        return
    if not isinstance(recorded_sha, str) or not recorded_sha:
        return
    located = _locate_relative_identity(Path(identity_path), source)
    if located is None:
        return
    actual = _sha256_file(located)
    if actual != recorded_sha:
        raise ValueError(
            f"产物身份自相矛盾：{source} 的 train_identity.source_run_identity "
            f"哈希不符（{located} 实际 sha256={actual}，记录 {recorded_sha}）")


def _check_window_matches_fold(block: Mapping[str, Any],
                               fold_payload: Mapping[str, Any] | None, *,
                               source: str, scope: str) -> None:
    """``train_window`` 与 ``fold`` 的训练窗必须逐字段相等（两者都存在时才校验）。

    显式 ``train_protocol`` 只说明意图，不能自证窗口：half_year 起点配 expanding
    ``train_window`` 这类组合会让下游按错误的训练规模解释产物，必须视为自相矛盾。
    """
    if fold_payload is None:
        return
    window = block.get("train_window")
    if not isinstance(window, Mapping):
        return
    for window_key, fold_key in (("start", "train_start"), ("end", "train_end")):
        recorded = window.get(window_key)
        folded = fold_payload.get(fold_key)
        if not isinstance(recorded, str) or not isinstance(folded, str):
            continue
        if recorded != folded:
            raise ValueError(
                f"产物身份自相矛盾：{source} 的 {scope}train_window.{window_key}="
                f"{recorded!r} 与 fold.{fold_key}={folded!r} 不一致；"
                f"拒绝采信显式 {PROTOCOL_FIELD}")


def _resolve_train_identity_block(nested: Mapping[str, Any],
                                  fold_set_hint: str | None, *,
                                  source: str) -> ArtifactIdentity | None:
    """用内嵌 ``train_identity`` 做权威溯源；信息不足时返回 ``None``。

    ``train_identity`` 的 ``fold`` 是完整折窗对象（不是推理层的折名字符串），
    因此既能用显式 ``train_protocol``，也能在缺字段时按窗口反推。

    若内嵌 ``source_run_identity`` 指向的文件**当前可读**，则顺带核对
    ``source_run_identity_sha256``（不一致 raise）；文件不可达时只作证据字段，
    不做弱化推断。
    """
    _verify_source_identity_sha(nested, source=source)
    fold_set = nested.get("fold_set") or fold_set_hint
    fold_payload = nested.get("fold")
    if not isinstance(fold_payload, Mapping):
        fold_payload = None
    explicit = nested.get(PROTOCOL_FIELD)
    if explicit is not None:
        protocol = _normalize_protocol(str(explicit))
        _check_protocol_consistency(protocol, fold_payload, fold_set, source=source,
                                    block=nested, scope="train_identity.")
        return ArtifactIdentity(protocol, f"train_identity.{PROTOCOL_FIELD}", source)
    if fold_payload is not None:
        _check_window_matches_fold(nested, fold_payload, source=source,
                                   scope="train_identity.")
        protocol = _protocol_from_fold_window(fold_payload, fold_set, source=source)
        return ArtifactIdentity(protocol, "train_identity.fold 窗口反推", source)
    return None


def identity_protocol(payload: Mapping[str, Any],
                      fold_set_hint: str | None = None, *,
                      source: str = "<payload>",
                      legacy_expanding_root: bool = False) -> ArtifactIdentity:
    """从一份产物 payload 判定训练协议（权威：内嵌身份 > 显式字段 > 窗口反推）。

    ``fold`` 在推理层是折名字符串（如 ``"F1"``），在训练/回测层是完整折窗对象；
    字符串折名没有窗口可核，**不构成**溯源失败——此时只要求显式协议字段或内嵌
    ``train_identity`` 给出身份。

    ``fold_set_hint`` 用于 payload 自身没有 ``fold_set`` 的历史产物。
    ``legacy_expanding_root`` 表示该产物位于已知历史 expanding 根（由调用方按目录
    路径判定）。仅当请求侧是 expanding 且产物既无协议字段也无折窗时才使用它兜底：
    这不是「缺字段 = expanding」的默认，而是「已知历史 expanding 根 + 无身份字段」
    的显式兼容凭据。
    """
    fold_set = payload.get("fold_set") or fold_set_hint
    raw_fold = payload.get("fold")
    fold_payload = raw_fold if isinstance(raw_fold, Mapping) else None
    explicit = payload.get(PROTOCOL_FIELD)

    nested = payload.get("train_identity")
    if isinstance(nested, Mapping):
        nested_identity = _resolve_train_identity_block(nested, fold_set, source=source)
        if nested_identity is not None:
            if explicit is not None:
                top_protocol = _normalize_protocol(str(explicit))
                if top_protocol != nested_identity.protocol:
                    raise ValueError(
                        f"产物身份自相矛盾：{source} 顶层 {PROTOCOL_FIELD}="
                        f"{top_protocol!r}，但 train_identity 记录 "
                        f"{nested_identity.protocol!r}（依据：{nested_identity.evidence}）")
            if fold_payload is not None:
                _check_protocol_consistency(nested_identity.protocol, fold_payload,
                                            fold_set, source=source,
                                            block=payload)
            return nested_identity

    if explicit is not None:
        protocol = _normalize_protocol(str(explicit))
        if fold_payload is not None:
            _check_protocol_consistency(protocol, fold_payload, fold_set, source=source,
                                        block=payload)
        return ArtifactIdentity(protocol, f"显式 {PROTOCOL_FIELD}", source)
    if fold_payload is not None:
        protocol = _protocol_from_fold_window(fold_payload, fold_set, source=source)
        return ArtifactIdentity(protocol, "fold 窗口反推（历史兼容凭据）", source)
    if legacy_expanding_root:
        # 调用方布尔断言本身不足以兜底：必须再核 ``source`` 路径确实落在已登记根上。
        if is_known_historical_expanding_path(source):
            return ArtifactIdentity(
                DEFAULT_PROTOCOL,
                "已知历史 expanding 根 + 产物无协议字段与折窗", source)
        raise ValueError(
            f"无法溯源训练协议：{source} 既无 {PROTOCOL_FIELD} 字段（含 train_identity），"
            f"也无 fold 窗口；调用方标记了 legacy_expanding_root，但该路径不在已登记的 "
            f"expanding 根白名单中（或含 half_year 标识）；"
            f"拒绝按目录名/缺字段兜底为 {DEFAULT_PROTOCOL}")
    raise ValueError(
        f"无法溯源训练协议：{source} 既无 {PROTOCOL_FIELD} 字段（含 train_identity），"
        f"也无 fold 窗口，且不在已知历史 expanding 根下；"
        f"拒绝按默认 {DEFAULT_PROTOCOL} 解释")


def is_known_historical_expanding_path(path: str | Path) -> bool:
    """路径落在**已登记**的历史 expanding 产物根下（白名单精确匹配 + half_year 排除）。

    目录名 ``walkforward*`` 本身不构成凭据：只有 :data:`LEGACY_EXPANDING_ROOTS`
    里登记过的根目录名才返回 ``True``，其余（含任意自造名、``*halfyear*``）
    一律返回 ``False``，由调用方走 fail-closed 分支。
    """
    resolved = Path(path)
    ancestor_names = [parent.name.lower() for parent in (resolved, *resolved.parents)]
    # 任一祖先目录名带 half_year 标识 → 一律不认（先整体排除，避免浅层白名单目录
    # 掩盖深层的 half_year 子目录）。
    if any(marker in name for name in ancestor_names for marker in HALF_YEAR_DIR_MARKERS):
        return False
    return any(name in LEGACY_EXPANDING_ROOTS for name in ancestor_names)


def resolve_artifact_identity(artifact_path: str | Path,
                              fold_set_hint: str | None = None, *,
                              legacy_expanding_root: bool | None = None,
                              ) -> ArtifactIdentity | None:
    """读产物并溯源；产物不存在返回 ``None``（首次生成路径）。"""
    path = Path(artifact_path)
    payload = _read_json_object(path)
    if payload is None:
        return None
    if legacy_expanding_root is None:
        legacy_expanding_root = is_known_historical_expanding_path(path)
    return identity_protocol(payload, fold_set_hint, source=str(path),
                             legacy_expanding_root=legacy_expanding_root)


def _raise_protocol_mismatch(source: str, recorded: str, requested: str,
                             evidence: str) -> None:
    hint = ""
    if requested == DEFAULT_PROTOCOL and recorded != DEFAULT_PROTOCOL:
        hint = (f"；该产物是 {recorded} 产物，但你请求了默认协议 {DEFAULT_PROTOCOL}，"
                f"请显式传 --train_protocol {recorded}")
    elif requested != DEFAULT_PROTOCOL and recorded == DEFAULT_PROTOCOL:
        hint = (f"；该产物是 {recorded} 产物（依据：{evidence}），"
                f"不能按 {requested} 解释")
    raise ValueError(
        f"训练协议与产物身份不一致：{source} 记录 "
        f"{PROTOCOL_FIELD}={recorded!r}（依据：{evidence}），"
        f"本次请求 train_protocol={requested!r}{hint}")


def _assert_identity_matches(artifact_path: str | Path, requested_protocol: str | None,
                             fold_set_hint: str | None,
                             legacy_expanding_root: bool | None) -> None:
    requested = _normalize_protocol(requested_protocol)
    path = Path(artifact_path)
    if legacy_expanding_root is None:
        legacy_expanding_root = is_known_historical_expanding_path(path)
    identity = resolve_artifact_identity(
        path, fold_set_hint, legacy_expanding_root=legacy_expanding_root)
    if identity is None:
        return
    if identity.protocol != requested:
        _raise_protocol_mismatch(str(path), identity.protocol, requested,
                                 identity.evidence)


def assert_protocol_matches_artifact(artifact_path: str | Path,
                                     requested_protocol: str | None,
                                     *, fold_set: str | None = None) -> None:
    """请求协议必须与已落盘产物身份一致；产物不存在时不校验。

    身份判定走 :func:`identity_protocol`：显式字段优先，缺失时用 fold 窗口反推；
    「已知历史 expanding 根 + 无身份字段」只在请求 expanding 时作为兼容凭据；
    其余无法溯源的情形一律 raise（不得兜底成 expanding）。
    """
    _assert_identity_matches(artifact_path, requested_protocol, fold_set, None)


def assert_protocol_matches_run_identity(identity_path: str | Path,
                                         requested_protocol: str | None,
                                         *, fold_set: str | None = None) -> None:
    """``run_identity.json`` 是权威训练身份源：请求协议必须与之一致。"""
    _assert_identity_matches(identity_path, requested_protocol, fold_set, None)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_train_identity_from_meta(meta: Mapping[str, Any], *,
                                     train_root: str | Path | None = None,
                                     fold_name: str | None = None,
                                     ) -> Path | None:
    """从推理 ``preds_meta`` 找到权威 ``run_identity.json`` 路径。

    优先级：
    1. ``meta["checkpoint"]`` 的父目录下的 ``run_identity.json``（并核对
       ``meta["train_identity_sha256"]`` 一致，不一致 raise）；
    2. ``train_root/<fold>/run_s*/run_identity.json``（调用方给出的训练根；
       多个候选取唯一匹配，否则 raise）。
    """
    checkpoint = meta.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint:
        candidate = Path(checkpoint).parent / "run_identity.json"
        if candidate.is_file():
            recorded_sha = meta.get("train_identity_sha256")
            if isinstance(recorded_sha, str) and recorded_sha:
                actual = _sha256_file(candidate)
                if actual != recorded_sha:
                    raise ValueError(
                        f"训练身份哈希不符：{candidate} 实际 sha256={actual}，"
                        f"meta 记录 {recorded_sha}；产物与训练身份不匹配")
            return candidate
    if train_root is not None and fold_name:
        candidates = sorted(Path(train_root).glob(f"{fold_name}/run_s*/run_identity.json"))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(
                f"训练身份歧义：{train_root}/{fold_name} 下有多个 run_identity.json "
                f"{[str(item) for item in candidates]}；请显式指定 run 目录")
    return None


def assert_preds_meta_protocol(meta_path: str | Path,
                               requested_protocol: str | None, *,
                               train_root: str | Path | None = None,
                               fold_set: str | None = None) -> None:
    """推理产物身份校验：新 meta 自带身份字段；旧 meta 溯源到训练 identity。

    历史 ``preds_meta``（冻结版）没有 ``train_protocol`` 与折窗，因此不能只看它
    是否存在。优先用 meta 内嵌身份；否则用 ``checkpoint``/``train_root`` 定位
    ``run_identity.json`` 作为权威来源；都找不到时按「已知历史 expanding 根」兼容，
    仍无法溯源则 raise。
    """
    requested = _normalize_protocol(requested_protocol)
    path = Path(meta_path)
    payload = _read_json_object(path)
    if payload is None:
        return
    if payload.get("kind") == "seed_ensemble":
        raise ValueError("seed_ensemble requires a multiple-parent consumer validation gate")
    if (payload.get(PROTOCOL_FIELD) is not None
            or isinstance(payload.get("fold"), Mapping)
            or isinstance(payload.get("train_identity"), Mapping)):
        _assert_identity_matches(path, requested, fold_set, None)
        return
    fold_name = payload.get("fold") if isinstance(payload.get("fold"), str) else None
    identity_path = resolve_train_identity_from_meta(
        payload, train_root=train_root, fold_name=fold_name)
    if identity_path is not None:
        assert_protocol_matches_run_identity(identity_path, requested,
                                            fold_set=fold_set)
        return
    if is_known_historical_expanding_path(path) and requested == DEFAULT_PROTOCOL:
        return
    raise ValueError(
        f"无法溯源推理产物身份：{path} 无 {PROTOCOL_FIELD}/折窗字段，"
        f"也定位不到权威 run_identity.json（train_root={train_root!r}）"
        f"且不在已知历史 expanding 根下；拒绝按默认 {DEFAULT_PROTOCOL} 解释")


def build_training_provenance(*, train_protocol: str, fold: Mapping[str, Any],
                              run_identity_path: str | Path,
                              fold_set: str | None = None) -> dict[str, Any]:
    """构造推理 meta 的可追溯身份块（写盘用）。

    含协议、折窗三窗、源 training identity 路径与 sha256，以及 ``git_head`` /
    ``n_train`` / ``best_epoch`` 摘要，使下游无需依赖 CLI 字段即可溯源。
    """
    identity_path = Path(run_identity_path)
    payload = _read_json_object(identity_path) or {}
    provenance: dict[str, Any] = {
        PROTOCOL_FIELD: str(train_protocol),
        "fold": dict(fold),
        "train_window": {"start": fold.get("train_start"), "end": fold.get("train_end")},
        "val_window": {"start": fold.get("val_start"), "end": fold.get("val_end")},
        "test_window": {"start": fold.get("test_start"), "end": fold.get("test_end")},
        "source_run_identity": str(identity_path),
        "source_run_identity_sha256": (
            _sha256_file(identity_path) if identity_path.is_file() else None),
        "source_train_git_head": payload.get("git_head"),
        "source_n_train": payload.get("n_train"),
        "source_best_epoch": payload.get("best_epoch"),
    }
    if fold_set is not None:
        provenance["fold_set"] = fold_set
    return provenance



def assert_fold_artifact_protocol(artifact_path: str | Path,
                                  requested_protocol: str | None, *,
                                  run_identity_path: str | Path | None = None,
                                  fold_set: str | None = None) -> None:
    """折级产物校验：优先用权威 ``run_identity.json`` 溯源，其次用产物自身窗口。

    ``run_identity_path`` 存在时以它为准（``backtest.json`` 的 CLI 字段不可单独作
    历史凭据）；不存在时回落到产物 payload 的 fold 窗口反推。
    """
    if run_identity_path is not None and Path(run_identity_path).is_file():
        assert_protocol_matches_run_identity(run_identity_path, requested_protocol,
                                             fold_set=fold_set)
        return
    assert_protocol_matches_artifact(artifact_path, requested_protocol,
                                     fold_set=fold_set)


def assert_continuous_artifact_protocol(artifact_path: str | Path,
                                        requested_protocol: str | None,
                                        *, preds_root: str | Path | None = None,
                                        fold_set: str | None = None) -> None:
    """连续账户产物校验：它自身不含训练折窗，身份只能来自显式字段或源预测。

    判定顺序：
    1. 产物写了 ``train_protocol`` → 直接比对；
    2. ``preds_root`` 可定位各折 ``preds_meta.json`` → 追到 ``run_identity.json``；
    3. 产物位于已知历史 expanding 根且请求 expanding → 兼容；
    4. 其余 → raise（不得按默认 expanding 兜底）。
    """
    requested = _normalize_protocol(requested_protocol)
    path = Path(artifact_path)
    payload = _read_json_object(path)
    if payload is None:
        return
    explicit = payload.get(PROTOCOL_FIELD)
    if explicit is not None:
        recorded = _normalize_protocol(str(explicit))
        if recorded != requested:
            _raise_protocol_mismatch(str(path), recorded, requested,
                                     f"显式 {PROTOCOL_FIELD}")
        return
    if preds_root is not None:
        fold_names = [str(item) for item in
                      (payload.get("fold_names") or
                       [block.get("fold") for block in payload.get("fold_slices") or []])]
        checked = 0
        for name in fold_names:
            meta = Path(preds_root) / name / "preds_meta.json"
            if meta.is_file():
                assert_preds_meta_protocol(meta, requested, fold_set=fold_set)
                checked += 1
        if checked:
            return
    if requested == DEFAULT_PROTOCOL and is_known_historical_expanding_path(path):
        return
    raise ValueError(
        f"无法溯源连续账户产物身份：{path} 无 {PROTOCOL_FIELD} 字段，"
        f"preds_root={preds_root!r} 也定位不到源预测身份，且不在已知历史 expanding 根下；"
        f"拒绝按默认 {DEFAULT_PROTOCOL} 解释")


def assert_out_root_matches_protocol(out_root: str | Path,
                                     requested_protocol: str | None) -> None:
    """产物根目录名若带 half_year 标识，请求 expanding 一律报错（第二道防线）。"""
    requested = _normalize_protocol(requested_protocol)
    if requested != DEFAULT_PROTOCOL:
        return
    name = Path(out_root).name.lower()
    marker = next((item for item in HALF_YEAR_DIR_MARKERS if item in name), None)
    if marker is None:
        return
    raise ValueError(
        f"产物根目录 {out_root} 的目录名含 half_year 标识（{marker!r}），"
        f"但本次请求 train_protocol={DEFAULT_PROTOCOL!r}；"
        f"该目录是 half_year 产物，请显式传 --train_protocol half_year")


def _looks_like_half_year_root(path: Path) -> bool:
    name = path.name.lower()
    return any(marker in name for marker in HALF_YEAR_DIR_MARKERS)


def _same_path(left: Path, right: Path) -> bool:
    """路径等价比较：先比字面，再尝试 ``resolve``（目录可能还不存在）。"""
    if left == right:
        return True
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def assert_out_root_writable(out_root: str | Path,
                             requested_protocol: str | None,
                             *, expanding_root: str | Path | None = None) -> None:
    """写入前校验产物根的可写身份（不创建目录、不写任何东西）。

    ``expanding_root`` 是该折集自己的默认 expanding 根，由调用方给出：

    - 请求 ``expanding``：目录名带 half_year 标识 → raise（防写进 half_year 根）；
    - 请求 ``half_year``：目标等于该折集的 expanding 默认根 → raise（防覆写既有
      expanding 产物）；目标目录名带 half_year 标识 → 允许；
    - 其余目录不在根级判定，收窄到 :func:`assert_run_dir_identity` 逐 run 目录判定。

    ``expanding_root=None`` 时不做「等于默认 expanding 根」判定（只按目录名标识）。
    D0 的 half_year 与 expanding 共用 ``logs/walkforward``（历史现状、产物自带身份），
    因此该折集不传 ``expanding_root``，由 run 目录身份保护兜底。
    """
    requested = _normalize_protocol(requested_protocol)
    path = Path(out_root)
    if requested == DEFAULT_PROTOCOL:
        assert_out_root_matches_protocol(path, requested)
        return
    if _looks_like_half_year_root(path):
        return
    if expanding_root is not None and _same_path(path, Path(expanding_root)):
        raise ValueError(
            f"拒绝写入：产物根 {path} 是该折集的默认 {DEFAULT_PROTOCOL} 根，"
            f"但本次请求 train_protocol={requested!r}；"
            f"请改用 half_year 独立根（如 logs/walkforward_v2_halfyear）"
            f"或显式传 --out-root 指向 half_year 目录")


def assert_run_dir_identity(run_dir: str | Path,
                            requested_protocol: str | None,
                            *, fold_set: str | None = None) -> None:
    """写入前校验单个 run 目录的既有身份（不创建目录）。

    - 不存在或空目录 → 允许（首次生成）；
    - 非空且有 ``run_identity.json`` → 溯源协议必须等于请求协议，否则 raise；
    - 非空但没有 ``run_identity.json`` → raise（未知身份目录不得任意写入）。
    """
    requested = _normalize_protocol(requested_protocol)
    path = Path(run_dir)
    if not path.exists() or not path.is_dir():
        return
    try:
        entries = list(path.iterdir())
    except OSError as exc:
        raise ValueError(f"无法读取目标 run 目录 {path}（{exc}）") from exc
    if not entries:
        return
    identity_path = path / "run_identity.json"
    if not identity_path.is_file():
        raise ValueError(
            f"拒绝写入：目标 run 目录 {path} 非空但缺 run_identity.json，"
            f"无法确认其训练协议（请求 train_protocol={requested!r}）；"
            f"请改用新的 --out-root 或清理该目录")
    identity = resolve_artifact_identity(identity_path, fold_set)
    if identity is None or identity.protocol == requested:
        return
    raise ValueError(
        f"拒绝写入：run 目录 {path} 的既有身份为 train_protocol={identity.protocol!r}"
        f"（依据：{identity.evidence}），与本次请求 train_protocol={requested!r} 不符；"
        f"不得覆盖既有产物，请改用独立 --out-root")


def _iter_artifacts(root: Path, artifact_patterns: Sequence[str]) -> list[Path]:
    """按 glob 模式列出 ``root`` 下已存在的产物文件（去重后按路径排序）。"""
    found: set[Path] = set()
    for pattern in artifact_patterns:
        found.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(found)


def assert_protocol_matches_tree(root: str | Path,
                                 requested_protocol: str | None,
                                 artifact_patterns: Sequence[str], *,
                                 fold_set: str | None = None) -> None:
    """目录级校验：先查目录名，再逐个已存在产物溯源。

    ``artifact_patterns`` 是相对 ``root`` 的 glob（如 ``"*/run_s*/run_identity.json"``）。
    目录/产物都不存在时不做任何事（首次生成路径）。
    """
    resolved_root = Path(root)
    assert_out_root_matches_protocol(resolved_root, requested_protocol)
    for path in _iter_artifacts(resolved_root, artifact_patterns):
        assert_protocol_matches_artifact(path, requested_protocol, fold_set=fold_set)
