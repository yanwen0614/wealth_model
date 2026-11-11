"""滚动验证折集 v2（10 折；训练窗支持 expanding 与 half_year 两套协议）。

与 ``scripts.research.walkforward_folds``（D0 折集）的关系：
- **只复用 ``Fold`` dataclass**，折定义、聚合常量、校验全部独立，不触碰 D0 的任何常量；
- ``FOLDS_V2`` 常量本身是 **expanding 历史身份**：训练窗起点固定 ``2015-07-01``
  （R 组财务因子 2015-07 起非空率 97%+），每折从该起点膨胀到 ``train_end``；
- 半年协议不修改 ``FOLDS_V2``，而是经 ``folds_v2_for_protocol("half_year")`` 派生：
  ``train_start = half_year_train_start(train_end)``（复用 D0 折表同一实现），
  ``val``/``test`` 与 expanding **逐位相同**；
- **v2 的 F3–F10 与 D0 的 F1–F8 的 ``val``/``test`` 窗逐位相同**（``D0_TO_V2``），
  这是同 test 窗配对比较的前提。

v2 的 10 个 test 窗两两不重叠、首尾相接，覆盖 ``2020-10-01~2025-09-30``；全部
``test_end`` 早于烧样本红线（2026-01-01），因此 **10 折全部为验收折**，
``MIN_PASS_FOLDS_V2 = 8``（10 折口径 80%，与 D0 的 7/8 不可换算）。

本模块只做折定义与一致性校验，**不训练、不读数据**，可离线单元测试。

用法：
  uv run --project . python -m scripts.research.walkforward_folds_v2
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

from scripts.research.walkforward_folds import (
    TRAIN_PROTOCOLS,
    Fold,
    half_year_train_start,
)

__all__ = [
    "ACCEPTANCE_FOLD_NAMES_V2",
    "ACCEPTANCE_FOLDS_V2",
    "COVERAGE_END_V2",
    "COVERAGE_START_V2",
    "D0_TO_V2",
    "FOLD_NAMES_V2",
    "FOLD_SET_V2",
    "FOLDS_V2",
    "MIN_PASS_FOLDS_V2",
    "TRAIN_START_V2",
    "fold_v2_for_protocol",
    "folds_v2",
    "folds_v2_for_protocol",
    "get_fold_v2",
    "get_fold_v2_for_protocol",
    "validate_folds_v2",
    "validate_folds_v2_for_protocol",
]

TRAIN_START_V2 = "2015-07-01"
# 10 个 test 窗拼接后的理论覆盖区间（v2 折表定义）。
COVERAGE_START_V2 = "2020-10-01"
COVERAGE_END_V2 = "2025-09-30"
FOLD_SET_V2 = "v2"
# ``FOLDS_V2`` 常量是 expanding 历史身份；half_year 由派生函数生成，不改常量。
MIN_PASS_FOLDS_V2 = 8
# test_end 早于该日期的折才是验收折（v2 全部 10 折满足）。
BURNED_SAMPLE_START_V2 = "2026-01-01"

# 按时间升序存放，便于顺序校验与覆盖检查；日期均为闭区间。
FOLDS_V2: tuple[Fold, ...] = (
    Fold("F1", TRAIN_START_V2, "2020-03-31", "2020-04-01", "2020-09-30", "2020-10-01", "2021-03-31"),
    Fold("F2", TRAIN_START_V2, "2020-09-30", "2020-10-01", "2021-03-31", "2021-04-01", "2021-09-30"),
    Fold("F3", TRAIN_START_V2, "2021-03-31", "2021-04-01", "2021-09-30", "2021-10-01", "2022-03-31"),
    Fold("F4", TRAIN_START_V2, "2021-09-30", "2021-10-01", "2022-03-31", "2022-04-01", "2022-09-30"),
    Fold("F5", TRAIN_START_V2, "2022-03-31", "2022-04-01", "2022-09-30", "2022-10-01", "2023-03-31"),
    Fold("F6", TRAIN_START_V2, "2022-09-30", "2022-10-01", "2023-03-31", "2023-04-01", "2023-09-30"),
    Fold("F7", TRAIN_START_V2, "2023-03-31", "2023-04-01", "2023-09-30", "2023-10-01", "2024-03-31"),
    Fold("F8", TRAIN_START_V2, "2023-09-30", "2023-10-01", "2024-03-31", "2024-04-01", "2024-09-30"),
    Fold("F9", TRAIN_START_V2, "2024-03-31", "2024-04-01", "2024-09-30", "2024-10-01", "2025-03-31"),
    Fold("F10", TRAIN_START_V2, "2024-09-30", "2024-10-01", "2025-03-31", "2025-04-01", "2025-09-30"),
)

FOLD_NAMES_V2: tuple[str, ...] = tuple(fold.name for fold in FOLDS_V2)

# D0 折名 → v2 折名；该映射下 val/test 窗逐位相同（同 test 窗配对比较的前提）。
D0_TO_V2: dict[str, str] = {f"F{i}": f"F{i + 2}" for i in range(1, 9)}


def _as_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"非法日期 {value!r}（要求 YYYY-MM-DD）") from exc


def _next_day(value: str) -> str:
    return (_as_date(value) + timedelta(days=1)).isoformat()


# test_end 早于烧样本红线起点 → 验收折（v2 折表全部满足）。
ACCEPTANCE_FOLDS_V2: tuple[Fold, ...] = tuple(
    fold for fold in FOLDS_V2 if _as_date(fold.test_end) < _as_date(BURNED_SAMPLE_START_V2)
)
ACCEPTANCE_FOLD_NAMES_V2: tuple[str, ...] = tuple(fold.name for fold in ACCEPTANCE_FOLDS_V2)


def folds_v2() -> tuple[Fold, ...]:
    """返回 v2 全部 10 折（原对象本身，不做协议派生）。"""
    return FOLDS_V2


def get_fold_v2(name: str) -> Fold:
    """按折名取 v2 折定义；未知折名显式报错并列出可用折。"""
    key = str(name).strip().upper()
    for fold in FOLDS_V2:
        if fold.name == key:
            return fold
    raise ValueError(f"未知 v2 折名 {name!r}，可选 {list(FOLD_NAMES_V2)}")


def fold_v2_for_protocol(fold: Fold, protocol: str = "expanding") -> Fold:
    """按训练协议派生单折 v2；``expanding`` 原样返回（不复制、不改窗口）。

    ``half_year`` 只改 ``train_start``（复用 ``half_year_train_start``），
    ``train_end``/``val``/``test`` 与 expanding 逐位相同。
    """
    if protocol not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if protocol == "expanding":
        return fold
    return replace(fold, train_start=half_year_train_start(fold.train_end))


def folds_v2_for_protocol(protocol: str = "expanding") -> tuple[Fold, ...]:
    """按训练协议派生全部 10 折；``expanding`` 返回 ``FOLDS_V2`` 对象本身。"""
    if protocol not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if protocol == "expanding":
        return FOLDS_V2
    return tuple(fold_v2_for_protocol(fold, protocol) for fold in FOLDS_V2)


def get_fold_v2_for_protocol(name: str, protocol: str = "expanding") -> Fold:
    """按折名 + 训练协议取 v2 折定义。"""
    return fold_v2_for_protocol(get_fold_v2(name), protocol)


def _expected_train_start(fold: Fold, protocol: str) -> str:
    return (TRAIN_START_V2 if protocol == "expanding"
            else half_year_train_start(fold.train_end))


def validate_folds_v2_for_protocol(folds: tuple[Fold, ...], protocol: str = "expanding") -> None:
    """按训练协议断言 v2 折定义自洽；任一条不满足即 raise ValueError 并指明折名。

    在 ``validate_folds_v2`` 的窗口/覆盖检查之上追加两条协议相关断言：
    1. ``train_start`` 与协议口径一致（expanding 恒 ``TRAIN_START_V2``；
       half_year = ``half_year_train_start(train_end)``）；
    2. ``train_end``/``val``/``test`` 与 ``FOLDS_V2`` 同折**逐位相同**
       （协议只允许改训练窗起点）。
    """
    if protocol not in TRAIN_PROTOCOLS:
        raise ValueError(f"未知训练协议 {protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if len(folds) != 10:
        raise ValueError(f"v2 折数必须为 10，实际 {len(folds)}")
    names = [fold.name for fold in folds]
    if len(set(names)) != len(names):
        raise ValueError(f"v2 折名重复: {names}")
    if set(names) != set(FOLD_NAMES_V2):
        raise ValueError(f"v2 折名集合应为 {list(FOLD_NAMES_V2)}，实际 {names}")
    for fold in folds:
        expected_start = _expected_train_start(fold, protocol)
        if fold.train_start != expected_start:
            raise ValueError(
                f"{fold.name}: protocol={protocol} 要求 train_start={expected_start}，"
                f"实际 {fold.train_start!r}")
        baseline = get_fold_v2(fold.name)
        if (fold.train_end, fold.val_start, fold.val_end, fold.test_start, fold.test_end) != (
                baseline.train_end, baseline.val_start, baseline.val_end,
                baseline.test_start, baseline.test_end):
            raise ValueError(
                f"{fold.name}: protocol={protocol} 只允许改 train_start，"
                f"train_end/val/test 必须与 FOLDS_V2 逐位相同")
    _validate_v2_windows(folds)


def validate_folds_v2(folds: tuple[Fold, ...] = FOLDS_V2) -> None:
    """断言 v2 折定义自洽（expanding 口径，``train_start`` 恒为 ``TRAIN_START_V2``）。

    检查项：
    1. 折数为 10、折名唯一、``train_start`` 恒为 ``TRAIN_START_V2``；
    2. 每折 ``train_end < val_start <= val_end < test_start <= test_end``；
    3. 按 ``test_start`` 升序后，10 个 test 窗两两不重叠且首尾相接；
    4. test 窗拼接后起点 ``COVERAGE_START_V2``、终点 ``COVERAGE_END_V2``。
    """
    if len(folds) != 10:
        raise ValueError(f"v2 折数必须为 10，实际 {len(folds)}")
    names = [fold.name for fold in folds]
    if len(set(names)) != len(names):
        raise ValueError(f"v2 折名重复: {names}")
    for fold in folds:
        if fold.train_start != TRAIN_START_V2:
            raise ValueError(
                f"{fold.name}: v2 要求 train_start={TRAIN_START_V2}，实际 {fold.train_start!r}")
    _validate_v2_windows(folds)


def _validate_v2_windows(folds: tuple[Fold, ...]) -> None:
    """协议无关的窗口自洽检查：段序、test 窗首尾相接、覆盖区间端点。"""
    for fold in folds:
        if not _as_date(fold.train_start) < _as_date(fold.train_end):
            raise ValueError(
                f"{fold.name}: train_start={fold.train_start} 必须早于 train_end={fold.train_end}")
        if not _as_date(fold.train_end) < _as_date(fold.val_start):
            raise ValueError(
                f"{fold.name}: train_end={fold.train_end} 必须早于 val_start={fold.val_start}")
        if not _as_date(fold.val_start) <= _as_date(fold.val_end):
            raise ValueError(f"{fold.name}: val_start={fold.val_start} 晚于 val_end={fold.val_end}")
        if not _as_date(fold.val_end) < _as_date(fold.test_start):
            raise ValueError(
                f"{fold.name}: val_end={fold.val_end} 必须早于 test_start={fold.test_start}")
        if not _as_date(fold.test_start) <= _as_date(fold.test_end):
            raise ValueError(f"{fold.name}: test_start={fold.test_start} 晚于 test_end={fold.test_end}")

    ordered = sorted(folds, key=lambda fold: fold.test_start)
    for left, right in zip(ordered, ordered[1:]):
        if not _as_date(left.test_end) < _as_date(right.test_start):
            raise ValueError(
                f"{left.name}/{right.name}: test 窗重叠或逆序 "
                f"({left.test_start}~{left.test_end} vs {right.test_start}~{right.test_end})")
        if _next_day(left.test_end) != right.test_start:
            raise ValueError(
                f"{left.name}/{right.name}: test 窗不连续，{left.test_end} 之后应为 "
                f"{_next_day(left.test_end)}，实际 {right.test_start}")
    if ordered[0].test_start != COVERAGE_START_V2:
        raise ValueError(f"v2 test 覆盖起点应为 {COVERAGE_START_V2}，实际 {ordered[0].test_start}")
    if ordered[-1].test_end != COVERAGE_END_V2:
        raise ValueError(f"v2 test 覆盖终点应为 {COVERAGE_END_V2}，实际 {ordered[-1].test_end}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="v2 折定义（expanding / half_year 两套训练窗）")
    parser.add_argument("--protocol", choices=TRAIN_PROTOCOLS, default="expanding",
                        help="训练窗协议：expanding（默认，历史口径）/ half_year")
    args = parser.parse_args(argv)

    folds = folds_v2_for_protocol(args.protocol)
    validate_folds_v2_for_protocol(folds, protocol=args.protocol)
    header = f"{'折':<4} {'train':<27} {'val':<27} {'test':<27}"
    print(header)
    print("-" * len(header))
    for fold in folds:
        train = f"{fold.train_start}~{fold.train_end}"
        val = f"{fold.val_start}~{fold.val_end}"
        test = f"{fold.test_start}~{fold.test_end}"
        print(f"{fold.name:<4} {train:<27} {val:<27} {test:<27}")
    print(f"\n折集={FOLD_SET_V2} protocol={args.protocol}；共 {len(folds)} 折，test 窗覆盖 "
          f"{COVERAGE_START_V2} ~ {COVERAGE_END_V2}（两两不重叠、首尾相接）；"
          f"验收折 {len(ACCEPTANCE_FOLDS_V2)} 折，"
          f"阈值 {MIN_PASS_FOLDS_V2}/{len(ACCEPTANCE_FOLDS_V2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
