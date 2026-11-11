"""完整日历重推理：用 `require_labels=False` 覆盖到声明窗结束日。

与 ``walkforward_eval.evaluate_fold`` 的区别：
- 后者要求未来标签可用，因此止于 `test_end − (H+1)` 个交易日；
- 本脚本只要求历史窗口，覆盖整个声明窗，供账户回测使用。

产物写入独立目录：d0（默认）写 ``logs/walkforward_d0_fullcalendar``，v2 写
``logs/walkforward_v2_fullcalendar``；两者都不覆盖 ``walkforward_d0``（旧标签耦合基线）、
``walkforward_d0_peakfix``（冻结回测）或 ``walkforward_v2``（v2 checkpoint）。

**验收门槛**（任一不满足即中止，不标成功）：
1. `(code,date)` 键唯一；
2. 分数全部有限、日期不越界；
3. 旧键不无解释地消失（`missing` 必须为 0）；
4. 共同样本分数差 ≤ `MAX_SCORE_DIFF`；
5. 覆盖日期对照交易日历，逐日样本数落盘；
6. 共同日期前 100 候选与第 600 名退出边界无无法解释的排序变化。

manifest 记录两代预测的父子关系：新旧 preds SHA、checkpoint SHA、训练身份 SHA、
数据 SHA、推理代码指纹、特征列序、bins/centers、共同/新增/缺失键计数、逐日覆盖。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.defaults import DEFAULT_BINS, DEFAULT_PARQUET
from scripts.research.protocol_identity import (
    assert_out_root_writable,
    assert_preds_meta_protocol,
    assert_protocol_matches_run_identity,
    build_training_provenance,
)
from scripts.research.walkforward_eval import load_preds
from scripts.research.walkforward_folds import TRAIN_PROTOCOLS, Fold, fold_for_protocol, get_fold
from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol

FOLDS_ALL = [f"F{i}" for i in range(1, 9)]
# 折集默认产物根：d0 保持既有目录，v2 用独立目录，避免误读 D0 checkpoint 或覆写 D0 预测。
DEFAULT_OUT_ROOT_BY_FOLD_SET = {
    "d0": "logs/walkforward_d0_fullcalendar",
    "v2": "logs/walkforward_v2_fullcalendar",
}
DEFAULT_OLD_ROOT_BY_FOLD_SET = {
    "d0": "logs/walkforward_d0",
    "v2": "logs/walkforward_v2",
}
# 半年协议下的 v2 产物根：推理产物与 expanding 完全隔离（不误读、不覆写）。
HALF_YEAR_OUT_ROOT_BY_FOLD_SET = {
    "v2": "logs/walkforward_v2_halfyear_fullcalendar",
}
HALF_YEAR_OLD_ROOT_BY_FOLD_SET = {
    "v2": "logs/walkforward_v2_halfyear",
}


def _resolve_fold(fold_name: str, fold_set: str,
                  train_protocol: str = "expanding") -> Fold:
    """按折集 + 训练协议取折定义（``expanding`` 返回折表原对象）。"""
    if fold_set == "v2":
        return get_fold_v2_for_protocol(fold_name, train_protocol)
    return fold_for_protocol(get_fold(fold_name), train_protocol)


def default_folds(fold_set: str) -> list[str]:
    """折集默认折列表：d0 为 F1–F8（验收折），v2 为 F1–F10。"""
    return FOLDS_ALL if fold_set == "d0" else [f"F{i}" for i in range(1, 11)]

# 数值护栏（本轮固定后端配置下的验收规则）
# - WARN_SCORE_DIFF：超过则告警并记录明细，不中止（已知 batch 形状导致的数值敏感性）
# - HARD_SCORE_DIFF：超过则中止，视为可疑漂移
# 这两个数都不是「语义漂移 vs 浮点误差」的天然分界，必须与输入一致性、
# 机制证据、以及下面的策略边界检查一起使用。
WARN_SCORE_DIFF = 1e-6
HARD_SCORE_DIFF = 1e-4
# 排序核验位次（与策略实现强绑定，改动策略需同步）：
# - 买入：`TargetStrategy._buy_orders` 中 `slots = max(10 - len(occupied), 0)`、
#   `candidates = candidates[:slots]`，因此**最多买 10 只**，且按排名顺序取。
#   能买到的最深位次 = 前 `MAX_HOLDINGS` 名全部被 occupied 时退到第 11 名之后的情况，
#   但此时 `slots` 已为 0，不会买入。故买入判据只需覆盖前 `MAX_HOLDINGS` 名；
#   取 20 留出「占用集与实际持仓口径差异」的余量。
# - 退出：target 网格 sell_buffer ∈ {0,200,500}，实际退出阈值 = target_size + sell_buffer，
#   最大 200+500=700；必须对**全部实际阈值**比较 rank<=K 的成员集合，
#   而不是只看第 K 名是否同一只（599/601 交换时第 600 名不变但成员已变）。
MAX_HOLDINGS_POLICY = 10
RANK_CHECK_BUY_PREFIX = 20
TARGET_SIZES = (60, 80, 100, 120, 150, 200)
SELL_BUFFERS = (0, 200, 500)
ROLLING_TOP_NS = (8, 9, 10, 11, 12)
RANK_DIAGNOSTIC_TOPN = 100
RANK_CHECK_EXIT = 600


def _exit_thresholds() -> list[int]:
    """target 网格的全部实际退出阈值（target_size + sell_buffer）。"""
    return sorted({t + b for t in TARGET_SIZES for b in SELL_BUFFERS})


class CoverageError(RuntimeError):
    """覆盖/一致性门槛未通过；调用方必须中止而不是继续下一折。"""


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _script_sha256() -> str:
    return _sha256(Path(__file__).resolve())


def _ckpt_meta(ckpt_path: Path) -> dict:
    """checkpoint 同目录的 config.json / run_identity.json（权威来源）。"""
    out: dict = {}
    cfg_path = ckpt_path.parent / "config.json"
    if cfg_path.is_file():
        try:
            out.update(json.loads(cfg_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    ident_path = ckpt_path.parent / "run_identity.json"
    if ident_path.is_file():
        try:
            rid = json.loads(ident_path.read_text(encoding="utf-8"))
            out.setdefault("LABEL_MODE", rid.get("label_mode"))
            out.setdefault("HORIZON", rid.get("predicted_horizon"))
        except (json.JSONDecodeError, OSError):
            pass
    return out


def _ckpt_label_mode(ckpt_path: Path) -> str | None:
    return _ckpt_meta(ckpt_path).get("LABEL_MODE")


def _ckpt_horizon(ckpt_path: Path) -> int | None:
    return _ckpt_meta(ckpt_path).get("HORIZON")


def _load_pairs(npz_path: str) -> tuple[list[tuple[str, str]], np.ndarray]:
    """读预测缓存的 `(code, date)` 键与分数，并断言键唯一。"""
    z = load_preds(npz_path)
    dates = pd.to_datetime(np.asarray(z["dates"])).normalize()
    scores = np.asarray(z["exp_ret"], dtype=np.float64)
    keys = [(str(c), d.date().isoformat()) for c, d in zip(z["codes"], dates)]
    if len(keys) != len(set(keys)):
        dup = len(keys) - len(set(keys))
        raise CoverageError(f"{npz_path}: (code,date) 键重复 {dup} 条，拒绝继续")
    if not np.isfinite(scores).all():
        raise CoverageError(f"{npz_path}: exp_ret 含非有限值")
    return keys, scores


def _parse_key(key: str) -> tuple[str, str]:
    return key.split("|", 1)[0], key.split("|", 1)[1]


def _flatten(keys: list[tuple[str, str]], scores: np.ndarray) -> dict[str, float]:
    return {f"{c}|{d}": float(v) for (c, d), v in zip(keys, scores)}


def _trading_calendar(index_dir: str, start: str, end: str) -> list[str]:
    """声明窗内的指数交易日（覆盖核验的权威日历）。"""
    import glob
    import os

    cands = (
        glob.glob(os.path.join(index_dir, "000300.SH.parquet"))
        or glob.glob(os.path.join(index_dir, "*.parquet"))
    )
    if not cands:
        raise CoverageError(f"指数目录无 parquet: {index_dir}")
    frame = pd.read_parquet(cands[0], columns=["kline_time"])
    days = sorted({pd.Timestamp(d).normalize() for d in frame["kline_time"]})
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    return [d.date().isoformat() for d in days if lo <= d <= hi]


def _ordered(keys: list[str], scores: dict[str, float]) -> list[str]:
    """与策略一致的排序：分数降序，并列按 code 升序。"""
    return sorted(keys, key=lambda k: (-scores[k], k))


def _check_policy_impact(left_scores: dict[str, float],
                         right_scores: dict[str, float]) -> dict:
    """在**同一份股票集合**上比较策略边界，隔离出纯数值差异的影响。

    ``left_scores`` 与 ``right_scores`` 必须拥有完全相同的键集合
    （调用方已用「共同键换旧分数」构造）。比较：
    - 买入：有序前缀前 ``RANK_CHECK_BUY_PREFIX`` 名（覆盖 target_size 全部档）；
    - 退出：每个实际阈值 ``rank <= K`` 的成员集合（可检出 599/601 互换）。
    """
    if set(left_scores) != set(right_scores):
        raise ValueError("policy_impact 两侧键集合必须相同")
    by_day: dict[str, list[str]] = {}
    for key in left_scores:
        _, day = _parse_key(key)
        by_day.setdefault(day, []).append(key)

    thresholds = _exit_thresholds()
    buy_changed: list[str] = []
    exit_changed: dict[int, list[str]] = {t: [] for t in thresholds}
    days_checked = 0

    for day, keys in by_day.items():
        if len(keys) < 2:
            continue
        days_checked += 1
        left = _ordered(keys, left_scores)
        right = _ordered(keys, right_scores)
        if left[:RANK_CHECK_BUY_PREFIX] != right[:RANK_CHECK_BUY_PREFIX]:
            buy_changed.append(day)
        for thr in thresholds:
            if len(keys) <= thr:
                continue
            if set(left[:thr]) != set(right[:thr]):
                exit_changed[thr].append(day)

    exit_nonempty = {t: d for t, d in exit_changed.items() if d}
    return {
        "applicable": True,
        "comparison": "same_roster_new_scores_vs_old_reference_scores",
        "days_checked": days_checked,
        "buy_prefix_size": RANK_CHECK_BUY_PREFIX,
        "buy_prefix_changed_days": len(buy_changed),
        "buy_prefix_changed_day_list": buy_changed,
        "exit_thresholds_checked": thresholds,
        "exit_membership_changed": {str(t): len(d) for t, d in exit_nonempty.items()},
        "exit_membership_changed_days": {str(t): d for t, d in exit_nonempty.items()},
        "exit_membership_changed_total": sum(len(d) for d in exit_nonempty.values()),
    }


def _diagnostic_tie_flip(common: list[str], new_scores: dict[str, float],
                         old_scores: dict[str, float]) -> dict:
    """诊断：共同键子集上 Top100 有序列表的浮点 tie-flip 规模（不参与放行）。"""
    by_day: dict[str, list[str]] = {}
    for key in common:
        _, day = _parse_key(key)
        by_day.setdefault(day, []).append(key)

    diag_changed = 0
    days_checked = 0
    for day, keys in by_day.items():
        if len(keys) <= RANK_DIAGNOSTIC_TOPN:
            continue
        days_checked += 1
        new_order = _ordered(keys, new_scores)
        old_order = _ordered(keys, old_scores)
        if new_order[:RANK_DIAGNOSTIC_TOPN] != old_order[:RANK_DIAGNOSTIC_TOPN]:
            diag_changed += 1
    return {
        "diagnostic_topn_size": RANK_DIAGNOSTIC_TOPN,
        "diagnostic_days_checked": days_checked,
        "diagnostic_topn_changed_days": diag_changed,
        "note": "共同键子集上的浮点 tie-flip 规模，仅记录，不参与放行判定",
    }


def _validate_fold(fold_name: str, *, preds_path: Path, old_root: Path, run_dir: str,
                   index_dir: str, parquet: str, device: str | None,
                   batch_size: int, max_codes: int, result: dict,
                   fold) -> dict:
    """对已生成的 preds 做完整验收并返回 meta payload（不含 completed 标记）。

    与推理解耦：可直接对已有 ``preds.npz`` 重新验收，无需重跑 GPU。
    """
    _ckpt_path = old_root / fold_name / run_dir / "best_model.pth"
    keys, scores = _load_pairs(str(preds_path))
    new_map = _flatten(keys, scores)
    days_new = sorted({k[1] for k in keys})

    # 标签可用性直接从 preds 计算（不依赖旧 meta，重验收也可用）
    _z = load_preds(str(preds_path))
    _true = np.asarray(_z["true_ret"], dtype=np.float64)
    n_samples = int(len(_true))
    n_labeled = int(np.isfinite(_true).sum())
    n_unlabeled = n_samples - n_labeled

    # --- 覆盖核验：对照交易日历 ---
    calendar = _trading_calendar(index_dir, fold.test_start, fold.test_end)
    missing_days = [d for d in calendar if d not in set(days_new)]
    out_of_range = [d for d in days_new if d < fold.test_start or d > fold.test_end]
    if out_of_range:
        raise CoverageError(f"{fold_name}: 预测日期越界 {out_of_range[:3]}")
    if missing_days:
        raise CoverageError(
            f"{fold_name}: 声明窗内仍有 {len(missing_days)} 个交易日无预测 "
            f"{missing_days[:5]}（完整日历未达成）")

    per_day = {d: int(sum(1 for k in keys if k[1] == d)) for d in days_new}
    if any(n <= 0 for n in per_day.values()):
        raise CoverageError(f"{fold_name}: 存在 0 样本的交易日")

    payload: dict = {
        "fold": fold_name,
        "purpose": result.get("purpose") or "trading_inference",
        "require_labels": False,
        "sampling": "none",
        "coverage": "full_calendar",
        "coverage_verified_against_calendar": True,
        "declared_window": {"start": fold.test_start, "end": fold.test_end,
                            "trading_days": len(calendar)},
        "label_mode": result.get("label_mode") or _ckpt_label_mode(_ckpt_path),
        "labels_present": "partial" if n_unlabeled else "complete",
        "horizon": result.get("horizon") or _ckpt_horizon(_ckpt_path),
        "y_ret_type": "open_open",
        "n_samples": n_samples,
        "n_labeled": n_labeled,
        "n_unlabeled": n_unlabeled,
        "first_signal_date": days_new[0],
        "last_signal_date": days_new[-1],
        "per_day_counts": per_day,
        "preds_sha256": _sha256(preds_path),
        "preds_format": "exp_ret/true_ret/dates/codes",
        "checkpoint": str(_ckpt_path),
        "checkpoint_sha256": _sha256(_ckpt_path),
        "train_identity_sha256": _sha256(_ckpt_path.parent / "run_identity.json"),
        "inference_script_sha256": _script_sha256(),
        "parquet": parquet,
        "parquet_size": Path(parquet).stat().st_size,
        "bins": list(map(float, DEFAULT_BINS)),
        "device": result.get("device") or device,
        "batch_size": batch_size,
        "max_codes": max_codes,
    }

    # --- 父子关系 ---
    old_preds = old_root / fold_name / "preds.npz"
    if old_preds.is_file():
        old_keys, old_scores = _load_pairs(str(old_preds))
        old_map = _flatten(old_keys, old_scores)
        common = sorted(set(new_map) & set(old_map))
        missing = sorted(set(old_map) - set(new_map))
        added = sorted(set(new_map) - set(old_map))
        diffs = [abs(new_map[k] - old_map[k]) for k in common]
        n_zero = sum(1 for d in diffs if d == 0.0)
        max_diff = max(diffs) if diffs else 0.0
        n_warn = sum(1 for d in diffs if d > WARN_SCORE_DIFF)
        n_hard = sum(1 for d in diffs if d > HARD_SCORE_DIFF)
        median_diff = float(np.median(diffs)) if diffs else 0.0

        # 新增键的原因分类（不能假定都在尾部）。以「全市场共同的最后可预测日」
        # 为界：旧路径的最后信号日之后属于全局标签截断；之前的属于个股缺标签。
        #   tail_horizon : 声明窗末端，全市场都缺 t+1+H 标签（全局截断）
        #   per_code_gap : 个股因停牌/缺价导致该日 t+1+H 不可算（旧路径按股剔除）
        old_last_day = max(_parse_key(k)[1] for k in old_map)
        new_days = sorted({_parse_key(k)[1] for k in added})
        added_tail = [k for k in added if _parse_key(k)[1] > old_last_day]
        added_gap = [k for k in added if _parse_key(k)[1] <= old_last_day]
        from collections import Counter as _Counter
        tail_by_day = dict(_Counter(_parse_key(k)[1] for k in added_tail))
        gap_by_code = dict(_Counter(_parse_key(k)[0] for k in added_gap))

        # 超告警线的键明细（用于人工复核是否触及策略边界）
        warn_keys = sorted(
            (k for k in common if abs(new_map[k] - old_map[k]) > WARN_SCORE_DIFF),
            key=lambda k: abs(new_map[k] - old_map[k]), reverse=True)

        payload["parent"] = {
            "preds": str(old_preds),
            "preds_sha256": _sha256(old_preds),
            "common": len(common),
            "added": len(added),
            "missing": len(missing),
            "added_days": new_days,
            "added_split": {
                "tail_horizon": len(added_tail),
                "per_code_gap": len(added_gap),
                "tail_by_day": tail_by_day,
                "per_code_gap_by_code": gap_by_code,
                "boundary_last_common_day": old_last_day,
            },
            "score_diff": {
                "max_abs": max_diff,
                "median_abs": median_diff,
                "n_exactly_zero": n_zero,
                "warn_threshold": WARN_SCORE_DIFF,
                "hard_threshold": HARD_SCORE_DIFF,
                "n_over_warn": n_warn,
                "n_over_hard": n_hard,
                "warn_keys_top": [
                    {"key": k, "new": new_map[k], "old": old_map[k],
                     "abs_diff": abs(new_map[k] - old_map[k])}
                    for k in warn_keys[:20]
                ],
            },
        }

        # --- 策略影响检查（review 要求：在**完整新名单**上对照） ---
        # 新增名单本身会合法改变交易，因此不能拿新旧两个不同名单比。
        # 构造：同一份新名单，共同键的分数换回旧参考值，新增键保留新分数。
        # 这样两边的股票集合完全相同，差异只来自共同键的数值差。
        replaced = dict(new_map)
        for k in common:
            replaced[k] = old_map[k]
        payload["policy_impact"] = _check_policy_impact(new_map, replaced)
        payload["diagnostics"] = _diagnostic_tie_flip(common, new_map, old_map)

        if missing:
            # 调试用小样本（max_codes>0）时，旧预测是全市场，键「消失」是样本范围差异。
            # 全市场模式（max_codes=0）下消失必须逐项解释，直接中止。
            if max_codes > 0:
                payload["parent"]["missing_note"] = (
                    f"max_codes={max_codes} 小样本调试，旧预测为全市场，"
                    f"{len(missing)} 个键仅在样本范围外")
            else:
                raise CoverageError(
                    f"{fold_name}: 旧预测有 {len(missing)} 个键在新路径消失 "
                    f"{missing[:5]}（必须逐项解释）")
        if n_hard > 0:
            raise CoverageError(
                f"{fold_name}: {n_hard} 个共同样本分数差超过硬上限 {HARD_SCORE_DIFF}，"
                f"最大 {max_diff:.3e}；先定位语义漂移再继续")
        impact = payload["policy_impact"]
        if impact["buy_prefix_changed_days"] > 0 or impact["exit_membership_changed_total"] > 0:
            raise CoverageError(
                f"{fold_name}: 完整新名单下策略边界发生变化"
                f"（买入 {impact['buy_prefix_changed_days']} 天，"
                f"退出 {impact['exit_membership_changed_total']} 个阈值日），必须逐项解释")
    else:
        payload["parent"] = {"preds": str(old_preds), "available": False}
        payload["policy_impact"] = {"applicable": False}
        payload["diagnostics"] = {"applicable": False}

    return payload



def run_fold(fold_name: str, *, parquet: str, out_root: Path, old_root: Path,
             device: str | None, batch_size: int, num_workers: int,
             max_codes: int, index_dir: str, run_dir: str = "run_s42",
             fold_set: str = "d0", train_protocol: str = "expanding") -> dict:
    import scripts.eval_bins_mapping as eval_mod

    fold = _resolve_fold(fold_name, fold_set, train_protocol)
    run_path = old_root / fold_name / run_dir / "best_model.pth"
    if not run_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {run_path}")
    # 写入前身份保护：训练身份、显式 out-root、既有 meta 都必须与请求协议一致。
    run_identity = run_path.parent / "run_identity.json"
    if run_identity.is_file():
        assert_protocol_matches_run_identity(run_identity, train_protocol,
                                            fold_set=fold_set)
    assert_out_root_writable(out_root, train_protocol,
                             expanding_root=DEFAULT_OUT_ROOT_BY_FOLD_SET.get(fold_set))
    fold_dir = out_root / fold_name
    existing_meta = fold_dir / "preds_meta.json"
    if existing_meta.is_file():
        assert_preds_meta_protocol(existing_meta, train_protocol, fold_set=fold_set)
    fold_dir.mkdir(parents=True, exist_ok=True)
    preds_path = fold_dir / "preds.npz"

    args = argparse.Namespace(
        checkpoint=str(run_path),
        parquet=parquet,
        val_start=fold.test_start,
        val_end=fold.test_end,
        feature_cols=None,
        seq_len=60,
        horizon=10,
        batch_size=batch_size,
        num_workers=num_workers,
        preds_cache=str(preds_path),
        max_codes=max_codes,
        max_windows_per_code=None,      # 完整日历禁止采样
        scaler_path=None,
        rolling_scope=None,
        featurenum=None,
        allow_fit_scaler=False,
        bins11_pct=None,
        bins13_pct=None,
        seed=42,
        device=device,
        out=None,
        y_ret_type="open_open",
        inference_only=True,
    )
    print(f"[{fold_name}] 完整日历推理 {fold.test_start}~{fold.test_end} → {preds_path}",
          flush=True)
    result = eval_mod.evaluate(args)
    if not preds_path.is_file():
        raise CoverageError(f"{fold_name}: 预测缓存未生成")

    payload = _validate_fold(
        fold_name, preds_path=preds_path, old_root=old_root, run_dir=run_dir,
        index_dir=index_dir, parquet=parquet, device=device,
        batch_size=batch_size, max_codes=max_codes, result=result, fold=fold)

    payload["completed"] = True
    # 可追溯身份：协议 + 折窗 + 源 run_identity 路径/sha256（下游无需依赖 CLI 字段）。
    payload["train_identity"] = build_training_provenance(
        train_protocol=train_protocol, fold=fold.as_dict(),
        run_identity_path=run_path.parent / "run_identity.json", fold_set=fold_set)
    if train_protocol != "expanding":
        payload["train_protocol"] = train_protocol
    (fold_dir / "preds_meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold_name}] 完成：{payload['n_samples']} 样本，"
          f"{payload['first_signal_date']}~{payload['last_signal_date']}，"
          f"共同 {payload['parent'].get('common')}，"
          f"新增 {payload['parent'].get('added')}，"
          f"最大差 {payload['parent'].get('score_diff', {}).get('max_abs')}", flush=True)
    return payload


def revalidate_fold(fold_name: str, *, out_root: Path, old_root: Path,
                    index_dir: str, parquet: str, device: str | None,
                    batch_size: int, max_codes: int,
                    run_dir: str = "run_s42", fold_set: str = "d0",
                    train_protocol: str = "expanding") -> dict:
    """对已有 ``preds.npz`` 重新验收并补写 meta，不重跑推理。

    读取既有产物前先溯源身份：``preds_meta`` 与训练 ``run_identity.json`` 必须与
    请求协议一致，防止把 half_year 产物按 expanding 重新验收（反之亦然）。
    """
    fold = _resolve_fold(fold_name, fold_set, train_protocol)
    preds_path = out_root / fold_name / "preds.npz"
    if not preds_path.is_file():
        raise FileNotFoundError(f"preds 不存在，需先推理: {preds_path}")
    meta_path = out_root / fold_name / "preds_meta.json"
    run_identity = old_root / fold_name / run_dir / "run_identity.json"
    if run_identity.is_file():
        assert_protocol_matches_run_identity(run_identity, train_protocol,
                                            fold_set=fold_set)
    if meta_path.is_file():
        assert_preds_meta_protocol(meta_path, train_protocol, fold_set=fold_set)
    result: dict = {}
    if meta_path.is_file():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            result = {
                "purpose": prev.get("purpose"),
                "label_mode": prev.get("label_mode"),
                "horizon": prev.get("horizon"),
                "n_samples": prev.get("n_samples"),
                "n_labeled": prev.get("n_labeled"),
                "n_unlabeled": prev.get("n_unlabeled"),
                "device": prev.get("device"),
            }
        except (json.JSONDecodeError, OSError):
            result = {}
    payload = _validate_fold(
        fold_name, preds_path=preds_path, old_root=old_root, run_dir=run_dir,
        index_dir=index_dir, parquet=parquet, device=device,
        batch_size=batch_size, max_codes=max_codes, result=result, fold=fold)
    payload["completed"] = True
    payload["revalidated_only"] = True
    payload["train_identity"] = build_training_provenance(
        train_protocol=train_protocol, fold=fold.as_dict(),
        run_identity_path=run_identity, fold_set=fold_set)
    if train_protocol != "expanding":
        payload["train_protocol"] = train_protocol
    (out_root / fold_name / "preds_meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold_name}] 重新验收通过：{payload['n_samples']} 样本，"
          f"买入变化 {payload['policy_impact'].get('buy_prefix_changed_days')}，"
          f"退出变化 {payload['policy_impact'].get('exit_membership_changed_total')}",
          flush=True)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="完整日历重推理（require_labels=False）")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--fold-set", choices=("d0", "v2"), default="d0",
                    help="折集：d0=历史 D0 折表（默认，产物写 logs/walkforward_d0*）；"
                         "v2=新一代 10 折（产物写 logs/walkforward_v2*）")
    ap.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                    help="训练窗协议：expanding（默认，历史口径）/ half_year"
                         "（v2+half_year 默认写 logs/walkforward_v2_halfyear_fullcalendar）")
    ap.add_argument("--out-root", default=None,
                    help="产物根目录；默认按折集 + 协议取 "
                         f"{DEFAULT_OUT_ROOT_BY_FOLD_SET} / {HALF_YEAR_OUT_ROOT_BY_FOLD_SET}")
    ap.add_argument("--old-root", default=None,
                    help="训练 checkpoint 根目录；默认按折集 + 协议取 "
                         f"{DEFAULT_OLD_ROOT_BY_FOLD_SET} / {HALF_YEAR_OLD_ROOT_BY_FOLD_SET}")
    ap.add_argument("--run-dir", default="run_s42",
                    help="old-root 下的训练 run 目录名（默认 run_s42；非 42 种子用 run_s<seed>）")
    ap.add_argument("--folds", nargs="*", default=None,
                    help="折列表；默认按折集取（d0=F1–F8，v2=F1–F10）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--max_codes", type=int, default=0,
                    help="0=全市场不截断（仅调试用小样本）")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--revalidate-only", action="store_true",
                    help="对已有 preds.npz 重新验收并补 meta，不重跑推理")
    return ap


def resolve_roots(fold_set: str, out_root: str | None, old_root: str | None,
                  train_protocol: str = "expanding") -> tuple[str, str]:
    """按折集 + 协议解析产物根与 checkpoint 根：显式值优先，否则用折集默认。

    只有 ``v2`` + ``half_year`` 走独立目录；``d0`` 与 ``v2`` + ``expanding``
    保持原默认值（行为零漂移）。
    """
    half_year = train_protocol == "half_year"
    default_out = (HALF_YEAR_OUT_ROOT_BY_FOLD_SET[fold_set] if half_year
                   and fold_set in HALF_YEAR_OUT_ROOT_BY_FOLD_SET
                   else DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set])
    default_old = (HALF_YEAR_OLD_ROOT_BY_FOLD_SET[fold_set] if half_year
                   and fold_set in HALF_YEAR_OLD_ROOT_BY_FOLD_SET
                   else DEFAULT_OLD_ROOT_BY_FOLD_SET[fold_set])
    return out_root or default_out, old_root or default_old


def resolve_folds(fold_set: str, folds: list[str] | None) -> list[str]:
    """按折集解析折列表：显式值优先，否则用折集默认（d0=F1–F8，v2=F1–F10）。"""
    return list(folds) if folds else default_folds(fold_set)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_root_str, old_root_str = resolve_roots(
        args.fold_set, args.out_root, args.old_root, args.train_protocol)
    folds = resolve_folds(args.fold_set, args.folds)

    import sys
    index_dir = args.index_dir or (
        "Z:/prd/kline_index/day" if sys.platform == "win32"
        else "data/test/kline_index/day")

    out_root = Path(out_root_str)
    out_root.mkdir(parents=True, exist_ok=True)
    old_root = Path(old_root_str)

    parquet_sha = _sha256(args.parquet)
    results: list[dict] = []
    # 复用已有 manifest 中已完成的折，避免中断恢复时丢失
    manifest_path = out_root / "manifest.json"
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            results = [p for p in prev.get("folds", []) if p.get("completed")]
        except (json.JSONDecodeError, OSError, KeyError):
            results = []

    for name in folds:
        if args.revalidate_only:
            payload = revalidate_fold(
                name, out_root=out_root, old_root=old_root,
                index_dir=index_dir, parquet=args.parquet,
                device=args.device, batch_size=args.batch_size,
                max_codes=args.max_codes, run_dir=args.run_dir,
                fold_set=args.fold_set, train_protocol=args.train_protocol)
        else:
            payload = run_fold(
                name, parquet=args.parquet, out_root=out_root, old_root=old_root,
                device=args.device, batch_size=args.batch_size,
                num_workers=args.num_workers, max_codes=args.max_codes,
                index_dir=index_dir, run_dir=args.run_dir,
                fold_set=args.fold_set, train_protocol=args.train_protocol)
        results = [p for p in results if p.get("fold") != name] + [payload]
        results.sort(key=lambda p: p["fold"])
        # 每折完成即刷新 manifest，进程中断也不会丢已完成结果
        manifest_path.write_text(
            json.dumps({
                "parquet": args.parquet,
                "parquet_sha256": parquet_sha,
                "parquet_size": Path(args.parquet).stat().st_size,
                "inference_script_sha256": _script_sha256(),
                "folds": results,
            }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n写入 {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
