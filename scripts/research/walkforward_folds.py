"""滚动验证折划分（expanding window，10 折）。

单一事实源：``docs/research/walkforward_prereg_20261101.md`` §2 的表。本模块只做
折定义与一致性校验，**不训练、不读数据**，因此可离线单元测试。

每折三段：
- ``train``：2013-01-01 起膨胀到 ``train_end``（含）；
- ``val``：``val_start``~``val_end`` 半年，仅用于 early stop；
- ``test``：``val_end`` 次日开始的半年，**唯一产出验收数字的窗口**，训练脚本不碰。

``test`` 窗 10 折两两不重叠、首尾相接覆盖 2021-10-01~2026-09-30。

**验收只用 F1–F8**：其 test 窗全部早于 2026-01-01，不触碰 2026-01~08 烧样本红线。
F9/F10 的 test 窗跨入烧样本区间，仅作诊断，不得进入判据计算（见预注册 §2.1）。

数据可用边界：F60 止于 2026-08-31，标签需 t+11 个交易日 → 可算标签日最晚 2026-08-14，
故 F10 的 test 窗实际被截断到 2026-08-14（见预注册 §2.2）。

用法：
  uv run --project . python -m scripts.research.walkforward_folds \
      --out logs/walkforward/folds.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

__all__ = [
    "ACCEPTANCE_FOLDS",
    "ACCEPTANCE_FOLD_NAMES",
    "BURNED_SAMPLE_START",
    "COVERAGE_END",
    "COVERAGE_START",
    "DIAGNOSTIC_FOLDS",
    "FOLDS",
    "TRAIN_START",
    "Fold",
    "get_fold",
    "validate_folds",
]

TRAIN_START = "2013-01-01"
# 10 个 test 窗拼接后的理论覆盖区间（预注册 §2「合计…覆盖 2021-10 ~ 2026-09」）。
COVERAGE_START = "2021-10-01"
COVERAGE_END = "2026-09-30"
# 烧样本红线起点：test 窗触达该日期及之后的折只能作诊断，不得用于验收（预注册 §2.1）。
BURNED_SAMPLE_START = "2026-01-01"


@dataclass(frozen=True)
class Fold:
    """单折窗口定义；日期均为闭区间 ``YYYY-MM-DD``。"""

    name: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str

    def as_dict(self) -> dict:
        return asdict(self)


# 预注册 §2 原表按 F10→F1 倒序列出；此处按时间升序存放，便于顺序校验与覆盖检查。
FOLDS: tuple[Fold, ...] = (
    Fold("F1", TRAIN_START, "2021-03-31", "2021-04-01", "2021-09-30", "2021-10-01", "2022-03-31"),
    Fold("F2", TRAIN_START, "2021-09-30", "2021-10-01", "2022-03-31", "2022-04-01", "2022-09-30"),
    Fold("F3", TRAIN_START, "2022-03-31", "2022-04-01", "2022-09-30", "2022-10-01", "2023-03-31"),
    Fold("F4", TRAIN_START, "2022-09-30", "2022-10-01", "2023-03-31", "2023-04-01", "2023-09-30"),
    Fold("F5", TRAIN_START, "2023-03-31", "2023-04-01", "2023-09-30", "2023-10-01", "2024-03-31"),
    Fold("F6", TRAIN_START, "2023-09-30", "2023-10-01", "2024-03-31", "2024-04-01", "2024-09-30"),
    Fold("F7", TRAIN_START, "2024-03-31", "2024-04-01", "2024-09-30", "2024-10-01", "2025-03-31"),
    Fold("F8", TRAIN_START, "2024-09-30", "2024-10-01", "2025-03-31", "2025-04-01", "2025-09-30"),
    Fold("F9", TRAIN_START, "2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
    Fold("F10", TRAIN_START, "2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
)

FOLD_NAMES: tuple[str, ...] = tuple(fold.name for fold in FOLDS)


def _as_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"非法日期 {value!r}（要求 YYYY-MM-DD）") from exc


def _next_day(value: str) -> str:
    return (_as_date(value) + timedelta(days=1)).isoformat()


# test_end 早于烧样本红线起点 → 验收折（预注册 §2.1）。
ACCEPTANCE_FOLDS: tuple[Fold, ...] = tuple(
    fold for fold in FOLDS if _as_date(fold.test_end) < _as_date(BURNED_SAMPLE_START)
)
DIAGNOSTIC_FOLDS: tuple[Fold, ...] = tuple(fold for fold in FOLDS if fold not in ACCEPTANCE_FOLDS)
ACCEPTANCE_FOLD_NAMES: tuple[str, ...] = tuple(fold.name for fold in ACCEPTANCE_FOLDS)


def get_fold(name: str) -> Fold:
    """按折名取折定义；未知折名显式报错并列出可用折。"""
    key = str(name).strip().upper()
    for fold in FOLDS:
        if fold.name == key:
            return fold
    raise ValueError(f"未知折名 {name!r}，可选 {list(FOLD_NAMES)}")


def validate_folds(folds: tuple[Fold, ...] = FOLDS) -> None:
    """断言折定义自洽；任一条不满足即 raise ValueError 并指明是哪个折。

    检查项：
    1. 折数为 10、折名唯一、``train_start`` 恒为 ``TRAIN_START``；
    2. 每折 ``train_end < val_start <= val_end < test_start <= test_end``；
    3. 按 ``test_start`` 升序后，10 个 test 窗两两不重叠且首尾相接；
    4. test 窗拼接后起点 ``COVERAGE_START``、终点 ``COVERAGE_END``。
    """
    if len(folds) != 10:
        raise ValueError(f"折数必须为 10，实际 {len(folds)}")
    names = [fold.name for fold in folds]
    if len(set(names)) != len(names):
        raise ValueError(f"折名重复: {names}")
    for fold in folds:
        if fold.train_start != TRAIN_START:
            raise ValueError(f"{fold.name}: train_start 必须为 {TRAIN_START}，实际 {fold.train_start!r}")
        if not _as_date(fold.train_end) < _as_date(fold.val_start):
            raise ValueError(
                f"{fold.name}: train_end={fold.train_end} 必须早于 val_start={fold.val_start}"
            )
        if not _as_date(fold.val_start) <= _as_date(fold.val_end):
            raise ValueError(f"{fold.name}: val_start={fold.val_start} 晚于 val_end={fold.val_end}")
        if not _as_date(fold.val_end) < _as_date(fold.test_start):
            raise ValueError(
                f"{fold.name}: val_end={fold.val_end} 必须早于 test_start={fold.test_start}"
            )
        if not _as_date(fold.test_start) <= _as_date(fold.test_end):
            raise ValueError(f"{fold.name}: test_start={fold.test_start} 晚于 test_end={fold.test_end}")

    ordered = sorted(folds, key=lambda fold: fold.test_start)
    for left, right in zip(ordered, ordered[1:]):
        if not _as_date(left.test_end) < _as_date(right.test_start):
            raise ValueError(
                f"{left.name}/{right.name}: test 窗重叠或逆序 "
                f"({left.test_start}~{left.test_end} vs {right.test_start}~{right.test_end})"
            )
        if _next_day(left.test_end) != right.test_start:
            raise ValueError(
                f"{left.name}/{right.name}: test 窗不连续，{left.test_end} 之后应为 "
                f"{_next_day(left.test_end)}，实际 {right.test_start}"
            )
    if ordered[0].test_start != COVERAGE_START:
        raise ValueError(f"test 覆盖起点应为 {COVERAGE_START}，实际 {ordered[0].test_start}")
    if ordered[-1].test_end != COVERAGE_END:
        raise ValueError(f"test 覆盖终点应为 {COVERAGE_END}，实际 {ordered[-1].test_end}")


def _format_table(folds: tuple[Fold, ...]) -> str:
    header = f"{'折':<4} {'train':<27} {'val':<27} {'test':<27}"
    lines = [header, "-" * len(header)]
    for fold in folds:
        train = f"{fold.train_start}~{fold.train_end}"
        val = f"{fold.val_start}~{fold.val_end}"
        test = f"{fold.test_start}~{fold.test_end}"
        lines.append(f"{fold.name:<4} {train:<27} {val:<27} {test:<27}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="滚动验证折定义（预注册 §2）")
    parser.add_argument("--out", default=None, help="落盘 JSON 路径，如 logs/walkforward/folds.json")
    args = parser.parse_args(argv)

    validate_folds()
    print(_format_table(FOLDS))
    print(f"\n共 {len(FOLDS)} 折，test 窗覆盖 {COVERAGE_START} ~ {COVERAGE_END}（两两不重叠、首尾相接）")

    if args.out:
        payload = {
            "source": "docs/research/walkforward_prereg_20261101.md §2",
            "train_start": TRAIN_START,
            "coverage": [COVERAGE_START, COVERAGE_END],
            "n_folds": len(FOLDS),
            "folds": [fold.as_dict() for fold in FOLDS],
        }
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"折定义已保存: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
