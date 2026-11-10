"""分批买入 / 分批退出的 episode 状态机骨架（v2 口径，纯状态、无预算与资格细节）。

实现依据：docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md
（678 行审定稿，sha256=ad7536b6f9310b4fd093af0b291a0a179802e59c4ee5dbd5e9f2e820794a68b0）

为什么另开文件：``batched_order_strategy.py`` 服务 D0 旧链路（后复权 + force 清算 +
标签耦合 preds），语义已冻结；v2 主档需要「成交驱动、持仓取自 core、占用并集」的
新骨架。本模块只定义状态与判定，不读行情、不读模型、不发单，因此可在纯单测里运行。

三条不可退让的口径：

1. **推进只由成交驱动**：``note_issue`` 只记录「发过哪一单」（bookkeeping），
   ``tranches_filled`` / ``filled_shares`` / 达标判定只能由 :meth:`EpisodeState.on_fill`
   推进。发单即推进会让「首个半仓卖单被 T+1 整单拒绝」被误记为「已退出一半」。
2. **持仓事实只来自 core**：:meth:`BatchedEpisodeBook.on_snapshot` 接受
   ``AccountState``（observer 的 ``post_state``）或 ``AccountView``，``hold_state``
   只读最近一次快照。**不得**用「episode 累计成交 > 0」推断持仓：卖出成交、送转权益
   上市、跨折携带都会让累计成交为正而实际无持仓。
3. **``request == 0`` 分两种**：已达标 → 完成 A 腿；未达标（locked / 零手 / 未凑满）
   → 等候，绝不视为完成。前者是收尾条件，后者是重试条件，混淆会让「买不到」变成
   「买完了」。

证据链（谁在何时推进了什么）由 ``execution_ledger`` 记录，本模块不重复落盘。

冷启动：``BatchedEpisodeBook.open_episode(..., initial_hold=HoldState(...))`` 可显式
声明首日已知持仓（跨折携带 / 连续账户）；不传时维持 ``known=False → WAIT`` 的保守语义。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "BatchedEpisodeBook",
    "EpisodeState",
    "HoldState",
    "ZeroRequestDecision",
    "ZeroRequestKind",
    "classify_zero_request",
]

# 终态里「没有成交」的集合：这些状态不推进 fill 计数，只记 unfilled_count。
_UNFILLED_TERMINAL_STATUSES = frozenset({"rejected", "skipped", "locked"})


class ZeroRequestKind(StrEnum):
    """``request == 0`` 的两种语义；不可互换。"""

    COMPLETE = "complete"
    WAIT = "wait"


@dataclass(frozen=True)
class ZeroRequestDecision:
    """``request == 0`` 的判定结果与原因（原因进证据，不参与逻辑分支）。"""

    kind: ZeroRequestKind
    reason: str

    @property
    def is_complete(self) -> bool:
        return self.kind is ZeroRequestKind.COMPLETE


@dataclass(frozen=True)
class HoldState:
    """单标的持仓事实（只从 core 快照派生）。

    ``known=False`` 表示尚无任何快照：此时「没有持仓」与「不知道」必须区分，
    否则冷启动的第一天会被当成「已清仓」。
    """

    code: str
    known: bool
    holds: bool
    shares: int
    locked_shares: int
    sellable_shares: int

    @property
    def is_flat(self) -> bool:
        return self.known and not self.holds


def _shares_of(entry: Any) -> int:
    """持仓条目股数：``AccountState`` 为 float、``AccountView`` 为 ``PositionView``。"""
    if isinstance(entry, bool) or entry is None:
        return 0
    if isinstance(entry, (int, float)):
        return max(int(entry), 0)
    shares = getattr(entry, "shares", None)
    if shares is None:
        return 0
    return max(int(shares), 0)


@dataclass
class EpisodeState:
    """单只标的从首次买入到清仓的一轮 episode。

    字段与设计 note 的 A 节一致；私有字段只做去重与订单→批次映射，不参与对外语义。
    """

    code: str
    episode_id: str
    target_shares: int = 0
    tranches_issued: int = 0
    tranches_filled: int = 0
    filled_shares: int = 0
    exit_started: bool = False
    exit_tranches_done: int = 0
    abandoned: bool = False
    unfilled_count: int = 0
    _fill_ids: set[str] = field(default_factory=set, repr=False)
    _filled_tranche_keys: set[str] = field(default_factory=set, repr=False)
    _order_shares: dict[str, int] = field(default_factory=dict, repr=False)
    _tranche_of_order: dict[str, int] = field(default_factory=dict, repr=False)
    _terminal_status: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError(f"code must be a non-empty string, got {self.code!r}")
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError(f"episode_id must be a non-empty string, got {self.episode_id!r}")
        for name in ("target_shares", "tranches_issued", "tranches_filled", "filled_shares",
                     "exit_tranches_done", "unfilled_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")

    # -- 发单（不推进） -------------------------------------------------

    def note_issue(self, order_id: str, tranche_index: int) -> None:
        """登记「已发第 i 批买单」。只记事实，不改 ``tranches_filled``/``filled_shares``。"""
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
        if isinstance(tranche_index, bool) or not isinstance(tranche_index, int) or tranche_index < 0:
            raise ValueError(f"tranche_index must be a non-negative int, got {tranche_index!r}")
        if order_id in self._tranche_of_order:
            raise ValueError(f"order_id {order_id!r} already issued for episode {self.episode_id!r}")
        self._tranche_of_order[order_id] = tranche_index
        if tranche_index + 1 > self.tranches_issued:
            self.tranches_issued = tranche_index + 1

    def tranche_of(self, order_id: str) -> int | None:
        return self._tranche_of_order.get(order_id)

    # -- 成交（唯一推进点） ---------------------------------------------

    def on_fill(self, fill_id: str, shares: int, *, order_id: str | None = None) -> bool:
        """记录一笔成交；返回 ``True`` 表示本次是新的推进，``False`` 表示重复投递。

        规则：``filled_shares`` 累加实际成交股数；``tranches_filled`` 统计「至少成交过
        一次」的**逻辑批次**数。批次键优先取 ``note_issue`` 登记的 tranche 序号——同一
        逻辑 tranche 的多个 attempt（不同 ``order_id``）只计一次；未登记的订单才退化为
        按 ``order_id`` 计。

        **无 ``order_id`` 是兼容路径**（core 未提供订单 id 的旧调用 / 手工回放），此时
        按 ``fill_id`` 计批次：每笔成交都算一批推进，``tranches_filled`` 会偏大。
        新代码不应依赖这条降级口径——核心链路（``run_account_backtest_from_orders``
        挂 observer）总会给稳定 ``order_id``。
        """
        if not isinstance(fill_id, str) or not fill_id.strip():
            raise ValueError(f"fill_id must be a non-empty string, got {fill_id!r}")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ValueError(f"fill shares must be a positive int, got {shares!r}")
        if order_id is not None and (not isinstance(order_id, str) or not order_id.strip()):
            raise ValueError(f"order_id must be a non-empty string or None, got {order_id!r}")
        if fill_id in self._fill_ids:
            return False
        self._fill_ids.add(fill_id)
        self.filled_shares += shares
        if order_id is not None:
            self._order_shares[order_id] = self._order_shares.get(order_id, 0) + shares
            tranche_key = f"tranche:{self._tranche_of_order[order_id]}" \
                if order_id in self._tranche_of_order else f"order:{order_id}"
        else:
            tranche_key = f"fill:{fill_id}"
        if tranche_key not in self._filled_tranche_keys:
            self._filled_tranche_keys.add(tranche_key)
            self.tranches_filled += 1
        return True

    def on_terminal(self, order_id: str, status: str) -> None:
        """记录订单终态（同状态重复幂等，**不同状态冲突即报错**）。

        未成交终态只累加 ``unfilled_count``，不推进任何 fill 计数。同一订单报出两种
        不同终态意味着证据链自相矛盾（例如曾判 filled 后又判 rejected），必须显式失败
        而不是静默覆盖。
        """
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
        if not isinstance(status, str) or not status.strip():
            raise ValueError(f"status must be a non-empty string, got {status!r}")
        normalized = status.strip().lower()
        previous = self._terminal_status.get(order_id)
        if previous is not None:
            if previous != normalized:
                raise ValueError(
                    f"order_id {order_id!r} already terminal as {previous!r}, "
                    f"refusing conflicting status {normalized!r}")
            return
        self._terminal_status[order_id] = normalized
        if normalized in _UNFILLED_TERMINAL_STATUSES:
            self.unfilled_count += 1

    def terminal_status_of(self, order_id: str) -> str | None:
        return self._terminal_status.get(order_id)

    def filled_shares_of(self, order_id: str) -> int:
        return self._order_shares.get(order_id, 0)

    # -- 收尾 -----------------------------------------------------------

    def is_target_met(self, hold: HoldState) -> bool:
        """达标 = 快照里确实有持仓，且累计成交不少于目标股数。

        ``target_shares <= 0`` 表示未显式设定目标：此时「有持仓且成交过」即算达标。
        任何情况下都不允许在无持仓时判定达标（卖出/送转/跨折会让累计成交为正）。
        """
        if not (hold.known and hold.holds) or self.filled_shares <= 0:
            return False
        if self.target_shares <= 0:
            return True
        return self.filled_shares >= self.target_shares

    def mark_abandoned(self) -> None:
        """全部批次都已发出且快照确认无持仓时置位；不释放任何名额记账（由调用方决定）。"""
        self.abandoned = True


def classify_zero_request(episode: EpisodeState, hold: HoldState,
                          *, lot_zero: bool = False) -> ZeroRequestDecision:
    """``request == 0`` 的语义判定：已达标 → COMPLETE，其余一律 WAIT。

    ``lot_zero`` 由调用方按引擎口径（预算折算整手后为 0）传入；本函数不猜价格。
    """
    if episode.is_target_met(hold):
        return ZeroRequestDecision(ZeroRequestKind.COMPLETE, "target_met")
    if lot_zero:
        return ZeroRequestDecision(ZeroRequestKind.WAIT, "zero_lot")
    if hold.locked_shares > 0:
        return ZeroRequestDecision(ZeroRequestKind.WAIT, "locked")
    if not hold.known:
        return ZeroRequestDecision(ZeroRequestKind.WAIT, "state_unknown")
    return ZeroRequestDecision(ZeroRequestKind.WAIT, "underfilled")


class BatchedEpisodeBook:
    """多 episode 的状态容器 + 最近一次 core 快照（持仓事实唯一来源）。

    生命周期由调用方驱动：``open_episode`` → ``note_issue`` → ``on_fill`` /
    ``on_terminal`` → ``on_snapshot`` 更新持仓 → ``classify_zero_request`` 判定收尾。
    本类不持有现金、不复制账户、不发单。

    ``note_issue`` / ``on_fill`` / ``on_terminal`` 是订单级入口（内部先解析
    ``order_id → code`` 再委托给 ``EpisodeState``）；``EpisodeState`` 的同名方法
    是单 episode 入口，两条路径语义一致。
    """

    def __init__(self) -> None:
        self._episodes: dict[str, EpisodeState] = {}
        self._hold_facts: dict[str, tuple[int, int]] | None = None
        self._seeded_holds: dict[str, HoldState] = {}
        self._order_to_code: dict[str, str] = {}

    # -- episode 生命周期 ----------------------------------------------

    def open_episode(self, code: str, *, episode_id: str | None = None,
                     target_shares: int = 0,
                     initial_hold: HoldState | None = None) -> EpisodeState:
        """开一个 episode。

        ``initial_hold``（可选）显式声明冷启动当天的已知持仓事实：跨折携带 / 连续账户
        首日无法从 observer 拿到「上一次快照」时，用它表达「已知起点」而不必等到第一
        个 SNAPSHOT。不传时维持保守语义——``hold_state`` 返回 ``known=False``，
        ``request == 0`` 判为 ``WAIT``。显式快照（``on_snapshot``）总是覆盖它。
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"code must be a non-empty string, got {code!r}")
        if code in self._episodes:
            raise ValueError(f"episode already open for {code!r}")
        if initial_hold is not None:
            if not isinstance(initial_hold, HoldState):
                raise TypeError(f"initial_hold must be a HoldState or None, got {type(initial_hold).__name__}")
            if initial_hold.code != code:
                raise ValueError(
                    f"initial_hold.code {initial_hold.code!r} != episode code {code!r}")
            if not initial_hold.known:
                raise ValueError("initial_hold must be a known state (known=False carries no information)")
            self._seeded_holds[code] = initial_hold
        resolved_id = episode_id if episode_id is not None else f"{code}#1"
        episode = EpisodeState(code=code, episode_id=resolved_id, target_shares=target_shares)
        self._episodes[code] = episode
        return episode

    def close_episode(self, code: str) -> EpisodeState:
        episode = self._episodes.pop(code, None)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        for order_id in [key for key, value in self._order_to_code.items() if value == code]:
            del self._order_to_code[order_id]
        self._seeded_holds.pop(code, None)
        return episode

    def episode(self, code: str) -> EpisodeState | None:
        return self._episodes.get(code)

    @property
    def episodes(self) -> tuple[EpisodeState, ...]:
        return tuple(self._episodes.values())

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted(self._episodes))

    # -- core 快照 -----------------------------------------------------

    def on_snapshot(self, account: Any) -> None:
        """只更新持仓事实；不改任何 episode 的批次/成交计数。"""
        positions = getattr(account, "positions", None)
        locked = getattr(account, "locked", None)
        if not isinstance(positions, Mapping):
            raise TypeError("account must expose a positions mapping")
        locked_map: Mapping[str, Any] = locked if isinstance(locked, Mapping) else {}
        facts: dict[str, tuple[int, int]] = {}
        for code, entry in positions.items():
            shares = _shares_of(entry)
            if shares <= 0:
                continue
            locked_shares = min(_shares_of(locked_map.get(code, 0)), shares)
            facts[str(code)] = (shares, locked_shares)
        self._hold_facts = facts

    def hold_state(self, code: str) -> HoldState:
        """最近一次快照下的持仓事实；``known=False`` 表示尚未收到任何快照。

        优先使用 ``on_snapshot`` 的最新事实；没有任何快照时回退到 ``open_episode``
        显式传入的 ``initial_hold``（冷启动已知起点），两者都没有才是 ``known=False``。

        **不用** ``episode.filled_shares`` 推断持仓：卖出成交 / 送转上市 / 跨折携带
        都会让累计成交为正但快照里没有该标的。
        """
        if self._hold_facts is None:
            seeded = self._seeded_holds.get(code)
            if seeded is not None:
                return seeded
            return HoldState(code=code, known=False, holds=False, shares=0,
                            locked_shares=0, sellable_shares=0)
        shares, locked_shares = self._hold_facts.get(code, (0, 0))
        holds = shares > 0
        return HoldState(code=code, known=True, holds=holds, shares=shares,
                        locked_shares=locked_shares,
                        sellable_shares=max(shares - locked_shares, 0))

    def zero_request_decision(self, code: str, *, lot_zero: bool = False) -> ZeroRequestDecision:
        episode = self._episodes.get(code)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        return classify_zero_request(episode, self.hold_state(code), lot_zero=lot_zero)

    # -- 按 order_id 分派（供 observer 消费 ExecutionUpdate） -------------

    def note_issue(self, code: str, order_id: str, tranche_index: int) -> EpisodeState:
        """登记发单并建立 ``order_id → code`` 映射；不推进任何成交计数。"""
        episode = self._episodes.get(code)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        episode.note_issue(order_id, tranche_index)
        self._order_to_code[order_id] = code
        return episode

    def code_for_order(self, order_id: str) -> str | None:
        return self._order_to_code.get(order_id)

    def on_fill(self, *, order_id: str | None, fill_id: str, shares: int,
                code: str | None = None) -> bool:
        """按订单分派成交；``order_id`` 未登记时用显式 ``code``，两者皆无则显式失败。"""
        resolved = code if code is not None else (
            self._order_to_code.get(order_id) if order_id is not None else None)
        episode = self._episodes.get(resolved) if resolved is not None else None
        if episode is None:
            raise KeyError(f"cannot resolve episode for order {order_id!r} / code {resolved!r}")
        return episode.on_fill(fill_id, shares, order_id=order_id)

    def on_terminal(self, order_id: str, status: str, *, code: str | None = None) -> None:
        """按订单分派终态；未知订单且无显式 code 时显式失败（不静默丢弃拒绝）。"""
        resolved = code if code is not None else self._order_to_code.get(order_id)
        episode = self._episodes.get(resolved) if resolved is not None else None
        if episode is None:
            raise KeyError(f"cannot resolve episode for order {order_id!r} / code {resolved!r}")
        episode.on_terminal(order_id, status)

    def abandon_if_unfilled(self, code: str) -> bool:
        """快照确认无持仓且已发出全部批次时置 ``abandoned``；返回是否本次置位。"""
        episode = self._episodes.get(code)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        hold = self.hold_state(code)
        if hold.known and hold.is_flat and episode.tranches_issued > 0:
            episode.mark_abandoned()
            return True
        return False
