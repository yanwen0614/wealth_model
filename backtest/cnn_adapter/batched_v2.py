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

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from backtest_core.contracts import OrderIntent, Side
from backtest_core.contracts.validation import ensure_calendar_date, ensure_tz_aware

__all__ = [
    "BatchedEpisodeBook",
    "BatchedOrdersStrategy",
    "BatchedPolicyV2",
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

    三条独立进度必须分开（不得互相代替）：

    - ``tranches_issued``：发单记账（**不推进任何进度**）。
    - ``tranches_settled``：建仓腿已收到 TERMINAL 的条数（成交/拒绝/部分成交都算一腿结束，
      与 note A.6 #2/#3/#4 一致）；它只决定「下一腿是否到点」。
    - ``tranches_filled`` / ``filled_shares``：**只有 FILL 才推进**，是持仓证据。

    ``tranches_issued > tranches_settled`` 表示有在途腿；在途期间不得再发下一腿
    （core 无撤单接口，见 note F.3）。
    """

    code: str
    episode_id: str
    target_shares: int = 0
    episode_target: float = 0.0
    start_index: int = -1
    tranches_issued: int = 0
    tranches_filled: int = 0
    tranches_settled: int = 0
    filled_shares: int = 0
    spent_cash: float = 0.0
    exit_started: bool = False
    exit_tranches_done: int = 0
    exit_leg_a_target: int = 0
    exit_filled_shares: int = 0
    exit_leg_a_completed_index: int | None = None
    exit_trigger_index: int | None = None
    exit_tranches_issued: int = 0
    abandoned: bool = False
    carry: bool = False
    unfilled_count: int = 0
    zero_request_reason: str | None = None
    _fill_ids: set[str] = field(default_factory=set, repr=False)
    _filled_tranche_keys: set[str] = field(default_factory=set, repr=False)
    _settled_tranche_keys: set[str] = field(default_factory=set, repr=False)
    _order_shares: dict[str, int] = field(default_factory=dict, repr=False)
    _tranche_of_order: dict[str, int] = field(default_factory=dict, repr=False)
    _terminal_status: dict[str, str] = field(default_factory=dict, repr=False)
    _exit_fill_ids: set[str] = field(default_factory=set, repr=False)
    _exit_filled_tranche_keys: set[str] = field(default_factory=set, repr=False)
    _exit_tranche_of_order: dict[str, int] = field(default_factory=dict, repr=False)
    _exit_order_shares: dict[str, int] = field(default_factory=dict, repr=False)
    _exit_terminal_status: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError(f"code must be a non-empty string, got {self.code!r}")
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError(f"episode_id must be a non-empty string, got {self.episode_id!r}")
        for name in ("target_shares", "tranches_issued", "tranches_filled", "tranches_settled",
                     "filled_shares", "exit_tranches_done", "exit_leg_a_target",
                     "exit_filled_shares", "exit_tranches_issued", "unfilled_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        spent = getattr(self, "spent_cash")
        if isinstance(spent, bool) or not isinstance(spent, (int, float)) or spent < 0.0:
            raise ValueError(f"spent_cash must be a non-negative float, got {spent!r}")
        target = getattr(self, "episode_target")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or target < 0.0:
            raise ValueError(f"episode_target must be a non-negative float, got {target!r}")
        start = getattr(self, "start_index")
        if isinstance(start, bool) or not isinstance(start, int):
            raise ValueError(  # noqa: TRY004
                f"start_index must be an int, got {start!r}")

    # -- 发单（不推进） -------------------------------------------------

    def note_issue(self, order_id: str, tranche_index: int) -> None:
        """登记「已发第 i 批买单」。只记事实，不改 ``tranches_settled``/``tranches_filled``。

        本方法只做 bookkeeping（含重复 order_id 拒绝），**不校验日程纪律**：
        「同一时刻只允许一腿在途」「只允许发下一腿」是策略层（``orders_for``）的不变量，
        由 :class:`BatchedOrdersStrategy` 用 ``tranches_settled`` 强制。放在这里会让
        手工回放/证据重放无法按顺序补记历史订单。
        """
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

    def on_fill(self, fill_id: str, shares: int, *, order_id: str | None = None,
                cash_delta: float | None = None) -> bool:
        """记录一笔**买入**成交；返回 ``True`` 表示本次是新的推进，``False`` 表示重复投递。

        规则：``filled_shares`` / ``spent_cash`` 累加实际成交；``tranches_filled`` 统计
        「至少成交过一次」的**逻辑批次**数。批次键优先取 ``note_issue`` 登记的 tranche
        序号——同一逻辑 tranche 的多个 attempt（不同 ``order_id``）只计一次；未登记的
        订单才退化为按 ``order_id`` 计。

        ``cash_delta`` 只接受买入侧的实际扣款（负数），用于 ``spent_cash`` 审计；
        卖出成交必须走 :meth:`on_exit_fill`，不得混入建仓累计。
        """
        if not isinstance(fill_id, str) or not fill_id.strip():
            raise ValueError(f"fill_id must be a non-empty string, got {fill_id!r}")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ValueError(f"fill shares must be a positive int, got {shares!r}")
        if order_id is not None and (not isinstance(order_id, str) or not order_id.strip()):
            raise ValueError(f"order_id must be a non-empty string or None, got {order_id!r}")
        if cash_delta is not None:
            if isinstance(cash_delta, bool) or not isinstance(cash_delta, (int, float)):
                raise ValueError(f"cash_delta must be a number or None, got {cash_delta!r}")
            if not math.isfinite(float(cash_delta)):
                raise ValueError(f"cash_delta must be finite, got {cash_delta!r}")
            if float(cash_delta) > 0.0:
                raise ValueError(
                    f"buy fill cash_delta must be <= 0 (cash outflow), got {cash_delta!r}; "
                    "sell fills belong to on_exit_fill")
        if fill_id in self._fill_ids:
            return False
        self._fill_ids.add(fill_id)
        self.filled_shares += shares
        if cash_delta is not None:
            self.spent_cash += -float(cash_delta)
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
        """记录**建仓腿**终态（同状态重复幂等，**不同状态冲突即报错**）。

        未成交终态只累加 ``unfilled_count``，不推进任何 fill 计数；但一腿一旦 TERMINAL，
        该腿即「结束」（note A.6 #2/#3/#4）：首次 TERMINAL 让 ``tranches_settled`` +1，
        使下一腿日程可以前进。**这不等于「已持有」**——持仓仍只由 FILL 与快照证明。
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
        tranche = self._tranche_of_order.get(order_id)
        tranche_key = f"tranche:{tranche}" if tranche is not None else f"order:{order_id}"
        if tranche_key not in self._settled_tranche_keys and tranche == self.tranches_settled:
            self._settled_tranche_keys.add(tranche_key)
            self.tranches_settled += 1

    def terminal_status_of(self, order_id: str) -> str | None:
        return self._terminal_status.get(order_id)

    def filled_shares_of(self, order_id: str) -> int:
        return self._order_shares.get(order_id, 0)

    # -- 退出腿（同样成交驱动） ------------------------------------------

    def begin_exit(self, *, index: int, held: int, tranches: int, lot_size: int) -> None:
        """触发退出：``exit_tranches == 1`` 不留下任何状态（逐日重判，note A.6 #6）。

        ``exit_tranches == 2`` 冻结 A 腿目标 ``((held // 2) // lot) * lot``；
        ``target == 0``（不足两手）时立刻视为 A 腿完成，``leg_a_completed_index`` 保持
        ``None``，B 腿当日即可发出（note「不足两手」）。
        """
        if self.exit_started:
            return
        self.exit_started = True
        self.exit_trigger_index = int(index)
        if tranches > 1:
            self.exit_leg_a_target = (int(held) // 2) // int(lot_size) * int(lot_size)

    def note_exit_issue(self, order_id: str, tranche_index: int) -> None:
        """登记已发退出腿；**不推进** ``exit_filled_shares`` / ``exit_tranches_done``。"""
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
        if isinstance(tranche_index, bool) or not isinstance(tranche_index, int) or tranche_index < 0:
            raise ValueError(f"tranche_index must be a non-negative int, got {tranche_index!r}")
        if order_id in self._exit_tranche_of_order:
            raise ValueError(f"exit order_id {order_id!r} already issued for {self.episode_id!r}")
        self._exit_tranche_of_order[order_id] = tranche_index
        if tranche_index + 1 > self.exit_tranches_issued:
            self.exit_tranches_issued = tranche_index + 1

    def on_exit_fill(self, fill_id: str, shares: int, *, order_id: str | None = None) -> bool:
        """记录一笔**卖出**成交；只推进退出腿，不触碰建仓累计。"""
        if not isinstance(fill_id, str) or not fill_id.strip():
            raise ValueError(f"fill_id must be a non-empty string, got {fill_id!r}")
        if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
            raise ValueError(f"fill shares must be a positive int, got {shares!r}")
        if order_id is not None and (not isinstance(order_id, str) or not order_id.strip()):
            raise ValueError(f"order_id must be a non-empty string or None, got {order_id!r}")
        if fill_id in self._exit_fill_ids:
            return False
        self._exit_fill_ids.add(fill_id)
        self.exit_filled_shares += shares
        if order_id is not None:
            self._exit_order_shares[order_id] = self._exit_order_shares.get(order_id, 0) + shares
            tranche_key = f"tranche:{self._exit_tranche_of_order[order_id]}" \
                if order_id in self._exit_tranche_of_order else f"order:{order_id}"
        else:
            tranche_key = f"fill:{fill_id}"
        if tranche_key not in self._exit_filled_tranche_keys:
            self._exit_filled_tranche_keys.add(tranche_key)
            self.exit_tranches_done += 1
        return True

    def on_exit_terminal(self, order_id: str, status: str) -> None:
        """退出腿终态：只做幂等与冲突检查，**不推进**任何退出计数。"""
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
        if not isinstance(status, str) or not status.strip():
            raise ValueError(f"status must be a non-empty string, got {status!r}")
        normalized = status.strip().lower()
        previous = self._exit_terminal_status.get(order_id)
        if previous is not None:
            if previous != normalized:
                raise ValueError(
                    f"exit order_id {order_id!r} already terminal as {previous!r}, "
                    f"refusing conflicting status {normalized!r}")
            return
        self._exit_terminal_status[order_id] = normalized

    @property
    def exit_leg_a_completed(self) -> bool:
        """A 腿是否已完成（``target == 0`` 视为当日直接完成，不设完成索引）。"""
        return self.exit_filled_shares >= self.exit_leg_a_target

    @property
    def exit_order_ids(self) -> tuple[str, ...]:
        return tuple(self._exit_tranche_of_order)

    def exit_terminal_status_of(self, order_id: str) -> str | None:
        return self._exit_terminal_status.get(order_id)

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
        """剩余建仓批次被取消时置位（排名掉出买入带 / 全部批次已发出仍无持仓）。"""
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

    **身份分配（episode_id / order_id）归 book 所有**，不归策略实例：``next_episode_id``
    与 ``next_order_id`` 使用 book 级单调计数器 + 只增不减的 ``seen_*`` 历史集合，
    因此「同一 book 上换一个策略实例」不会重用已关闭 episode 的 id，进而不会重用
    ``order_id``。唯一性作用域是**单个 book 实例的生命周期**：book 重建（新进程 / 新
    run）后计数器归零，跨进程唯一需调用方提供 run 级前缀隔离或外部注册。
    """

    def __init__(self) -> None:
        self._episodes: dict[str, EpisodeState] = {}
        self._hold_facts: dict[str, tuple[int, int]] | None = None
        self._seeded_holds: dict[str, HoldState] = {}
        self._order_to_code: dict[str, str] = {}
        self._episode_cycle: dict[str, int] = {}
        self._order_seq = 0
        self._seen_episode_ids: set[str] = set()
        self._seen_order_ids: set[str] = set()

    # -- 身份分配（book 级，只增不减） ----------------------------------

    @property
    def seen_episode_ids(self) -> frozenset[str]:
        """本 book 生命周期内分配/打开过的全部 episode_id（关闭不清除）。"""
        return frozenset(self._seen_episode_ids)

    @property
    def seen_order_ids(self) -> frozenset[str]:
        """本 book 生命周期内登记过的全部 order_id（关闭不清除）。"""
        return frozenset(self._seen_order_ids)

    @property
    def order_seq(self) -> int:
        return self._order_seq

    @property
    def episode_cycle(self) -> dict[str, int]:
        return dict(self._episode_cycle)

    def next_episode_id(self, code: str, *, start: int = 1) -> str:
        """分配本 book 内从未使用过的 ``{code}#{cycle}``；跳过历史占用（含已关闭）。

        ``start`` 只影响该 code 的**首次**分配，之后按 book 内 ``episode_cycle`` 单调
        递增；已打开/分配过的 id 全部留在 ``seen_episode_ids``（只增不减，关闭 episode
        也不清除），因此同一 book 上重复分配同一 code 必得到不同 id。分配本身不登记，
        由 :meth:`open_episode` 记录（分配后未开箱只留一个空洞，不会造成复用）。
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"code must be a non-empty string, got {code!r}")
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be a non-negative int, got {start!r}")
        cycle = self._episode_cycle.get(code, start)
        while True:
            candidate = f"{code}#{cycle}"
            cycle += 1
            if candidate not in self._seen_episode_ids:
                self._episode_cycle[code] = cycle
                return candidate

    def next_order_id(self, episode_id: str, side: str, tranche: int) -> str:
        """分配 book 级唯一 ``{episode_id}:{side}:{tranche}:{seq}``。

        计数器在 book 上，跨策略实例单调；``seen_order_ids`` 兜底拒绝任何重复（例如
        外部手工登记过的同串 id）。
        """
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError(f"episode_id must be a non-empty string, got {episode_id!r}")
        if not isinstance(side, str) or not side.strip():
            raise ValueError(f"side must be a non-empty string, got {side!r}")
        if isinstance(tranche, bool) or not isinstance(tranche, int) or tranche < 0:
            raise ValueError(f"tranche must be a non-negative int, got {tranche!r}")
        self._order_seq += 1
        order_id = f"{episode_id}:{side}:{tranche}:{self._order_seq}"
        while order_id in self._seen_order_ids:
            self._order_seq += 1
            order_id = f"{episode_id}:{side}:{tranche}:{self._order_seq}"
        return order_id

    def seed_identities(self, *, episode_ids: Sequence[str] = (),
                        order_ids: Sequence[str] = (), order_seq: int | None = None,
                        episode_cycle: Mapping[str, int] | None = None) -> None:
        """把已用身份登记进新建 book（反序列化 / 续用场景）。

        本类不做序列化；book 被重建时调用方必须用本方法把上一段生命周期里已用过的
        ``episode_id`` / ``order_id`` 交回来，否则计数器从零开始会与历史撞号。
        **跨进程唯一仍不由本类保证**：重建时必须同时给 run 级前缀或外部订单注册，
        本方法只保证「重建 book 不与调用方声明的历史冲突」。

        只能在 ``open_episode`` 之前调用；已打开 episode 时显式失败。
        """
        if self._episodes:
            raise ValueError("seed_identities must be called before any episode is open")
        for episode_id in episode_ids:
            if not isinstance(episode_id, str) or not episode_id.strip():
                raise ValueError(f"episode_id must be a non-empty string, got {episode_id!r}")
            self._seen_episode_ids.add(episode_id)
        for order_id in order_ids:
            if not isinstance(order_id, str) or not order_id.strip():
                raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
            self._seen_order_ids.add(order_id)
        if order_seq is not None:
            if isinstance(order_seq, bool) or not isinstance(order_seq, int) or order_seq < 0:
                raise ValueError(f"order_seq must be a non-negative int, got {order_seq!r}")
            self._order_seq = max(self._order_seq, order_seq)
        if episode_cycle is not None:
            for code, cycle in episode_cycle.items():
                if not isinstance(code, str) or not code.strip():
                    raise ValueError(f"episode_cycle code must be a non-empty string, got {code!r}")
                if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
                    raise ValueError(f"episode_cycle[{code!r}] must be a non-negative int, got {cycle!r}")
                self._episode_cycle[code] = max(self._episode_cycle.get(code, 0), cycle)

    # -- episode 生命周期 ----------------------------------------------

    def open_episode(self, code: str, *, episode_id: str | None = None,
                     target_shares: int = 0,
                     initial_hold: HoldState | None = None) -> EpisodeState:
        """开一个 episode。

        ``episode_id`` 缺省由 :meth:`next_episode_id` 分配（``{code}#1`` 起）；显式传入
        的 id 若在本 book 已被用过（含已关闭 episode）则显式失败——id 复用会让
        ``order_id`` 跟着复用，破坏层 1 对账。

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
        if episode_id is None:
            resolved_id = self.next_episode_id(code)
        else:
            if not isinstance(episode_id, str) or not episode_id.strip():
                raise ValueError(f"episode_id must be a non-empty string, got {episode_id!r}")
            if episode_id in self._seen_episode_ids:
                raise ValueError(
                    f"episode_id {episode_id!r} already used in this book; "
                    "reuse would also reuse order_id space")
            resolved_id = episode_id
        self._seen_episode_ids.add(resolved_id)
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
        """登记发单并建立 ``order_id → code`` 映射；不推进任何成交计数。

        book 级拒绝重复 ``order_id``（含已关闭 episode 的历史 id）：层 1 对账按
        ``(order_id, side, instrument_id)`` 唯一化，跨实例复用会把两笔订单并成一笔。
        """
        episode = self._episodes.get(code)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        self._claim_order_id(order_id)
        episode.note_issue(order_id, tranche_index)
        self._order_to_code[order_id] = code
        return episode

    def _claim_order_id(self, order_id: str) -> None:
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError(f"order_id must be a non-empty string, got {order_id!r}")
        if order_id in self._seen_order_ids:
            raise ValueError(
                f"order_id {order_id!r} already used in this book "
                f"(code {self._order_to_code.get(order_id)!r})")
        self._seen_order_ids.add(order_id)

    def code_for_order(self, order_id: str) -> str | None:
        return self._order_to_code.get(order_id)

    def on_fill(self, *, order_id: str | None, fill_id: str, shares: int,
                code: str | None = None, cash_delta: float | None = None) -> bool:
        """按订单分派**买入**成交；``order_id`` 未登记时用显式 ``code``，两者皆无则显式失败。"""
        resolved = code if code is not None else (
            self._order_to_code.get(order_id) if order_id is not None else None)
        episode = self._episodes.get(resolved) if resolved is not None else None
        if episode is None:
            raise KeyError(f"cannot resolve episode for order {order_id!r} / code {resolved!r}")
        return episode.on_fill(fill_id, shares, order_id=order_id, cash_delta=cash_delta)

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

    # -- 退出腿分派 -----------------------------------------------------

    def note_exit_issue(self, code: str, order_id: str, tranche_index: int) -> EpisodeState:
        """登记退出腿发单；不推进任何退出成交计数。

        与 :meth:`note_issue` 共用 book 级 ``seen_order_ids``：建仓腿与退出腿的
        ``order_id`` 不得互相撞车。
        """
        episode = self._episodes.get(code)
        if episode is None:
            raise KeyError(f"no open episode for {code!r}")
        self._claim_order_id(order_id)
        episode.note_exit_issue(order_id, tranche_index)
        self._order_to_code[order_id] = code
        return episode

    def on_exit_fill(self, *, order_id: str | None, fill_id: str, shares: int,
                     code: str | None = None) -> bool:
        """按订单分派**卖出**成交；只推进退出腿，不触碰建仓累计。"""
        resolved = code if code is not None else (
            self._order_to_code.get(order_id) if order_id is not None else None)
        episode = self._episodes.get(resolved) if resolved is not None else None
        if episode is None:
            raise KeyError(f"cannot resolve episode for exit order {order_id!r} / code {resolved!r}")
        return episode.on_exit_fill(fill_id, shares, order_id=order_id)

    def on_exit_terminal(self, order_id: str, status: str, *, code: str | None = None) -> None:
        resolved = code if code is not None else self._order_to_code.get(order_id)
        episode = self._episodes.get(resolved) if resolved is not None else None
        if episode is None:
            raise KeyError(f"cannot resolve episode for exit order {order_id!r} / code {resolved!r}")
        episode.on_exit_terminal(order_id, status)


# =============================================================================
# 下单生成器（成交驱动）
# =============================================================================

_WEIGHT_TABLE: Mapping[tuple[int, str], tuple[float, ...]] = {
    (1, "equal"): (1.0,),
    (2, "equal"): (0.5, 0.5),
    (3, "equal"): (1 / 3, 1 / 3, 1 / 3),
    (2, "front"): (0.6, 0.4),
    (3, "front"): (0.5, 0.3, 0.2),
    (2, "back"): (0.4, 0.6),
    (3, "back"): (0.2, 0.3, 0.5),
}


def tranche_weights(count: int, mode: str = "equal") -> tuple[float, ...]:
    """批次权重表；未知组合显式拒绝（不做隐式插值）。"""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    try:
        return _WEIGHT_TABLE[(count, mode)]
    except KeyError as exc:
        raise ValueError(f"unsupported tranche plan count={count!r} mode={mode!r}") from exc


@dataclass(frozen=True)
class BatchedPolicyV2:
    """分批政策包（成交驱动版）。

    ``entry_band`` 是**候选带名次上限**（「前 N 名」），冻结 note 的取值是 100：它与
    v2 候选带同义，**不是槽位数**。本政策**不校验** ``entry_band <= max_holdings``
    ——那条构造期一刀切属于旧 ``batched_order_strategy.BatchedPolicy``，不是本政策的
    语义；名额只由 ``max_holdings`` 约束，续建腿的资格复核用 ``rank <= entry_band``。

    ``exit_tranches == 1`` 是退化臂：退出严格逐日重判、无锁存（note A.6 #6）；
    ``exit_tranches == 2`` 才冻结 A 腿目标并引入 ``leg_a_completed_index`` + ``k_exit``。

    **最低佣金（约 25,000 元成交额被 5 元下限绑定）只是成本归因的分界，不是预算下限**：
    本类不据此抬高 ``cash_amount``、不新增小单过滤。
    """

    name: str = "batched_v2"
    tranches: int = 1
    interval: int = 3
    weight_mode: str = "equal"
    entry_band: int = 100
    exit_rank: int = 600
    exit_tranches: int = 1
    exit_interval: int = 3
    max_holdings: int = 10
    cash_reserve: float = 0.0
    lot_size: int = 100

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("policy name must be non-empty")
        for label, value in (("tranches", self.tranches), ("interval", self.interval),
                             ("entry_band", self.entry_band), ("exit_rank", self.exit_rank),
                             ("exit_tranches", self.exit_tranches),
                             ("exit_interval", self.exit_interval),
                             ("max_holdings", self.max_holdings), ("lot_size", self.lot_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} must be a positive int, got {value!r}")
        if self.exit_rank < self.entry_band:
            raise ValueError("exit_rank must be >= entry_band (滞后带不允许为负)")
        if self.exit_tranches > 2:
            raise ValueError("exit_tranches supports 1 or 2")
        if not 0.0 <= float(self.cash_reserve) < 1.0:
            raise ValueError(f"cash_reserve must be in [0, 1), got {self.cash_reserve!r}")
        tranche_weights(self.tranches, self.weight_mode)

    @property
    def weights(self) -> tuple[float, ...]:
        return tranche_weights(self.tranches, self.weight_mode)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "tranches": self.tranches, "interval": self.interval,
            "weight_mode": self.weight_mode, "weights": list(self.weights),
            "entry_band": self.entry_band, "exit_rank": self.exit_rank,
            "exit_tranches": self.exit_tranches, "exit_interval": self.exit_interval,
            "max_holdings": self.max_holdings, "cash_reserve": self.cash_reserve,
            "lot_size": self.lot_size,
        }


class BatchedOrdersStrategy:
    """按名次分批建仓 / 分批退出的 ``OrderStrategy``（**发单不推进，回报才推进**）。

    与旧 ``batched_order_strategy.BatchedOrderStrategy`` 的三处硬差异（旧实现已确认的缺陷）：

    1. 建仓批次日程由 ``tranches_settled``（该腿收到终态）推进，**发单本身不推进**；
       ``tranches_filled``/``filled_shares`` 只由 FILL 推进 —— ``ISSUED ≠ HELD``。
    2. 退出分片同样由成交推进（``exit_filled_shares``/``exit_tranches_done``）。
    3. 不要求 ``entry_band <= max_holdings``；首腿按 ``entry_band`` 候选带，续建腿按
       ``rank <= entry_band`` 复核（冻结 note A.6 #5），两者都不受槽位数封顶。

    持仓事实一律经 ``AccountView``（``positions[code].shares``）读取；观察者路径的
    ``AccountState.positions[code]`` 是数值，本类只在 :meth:`on_update` 里把它交给
    ``BatchedEpisodeBook.on_snapshot``（数值形状是允许的输入），**从不**对策略侧
    ``AccountView`` 做数值假设（C1 契约）。
    """

    def __init__(self, prediction_adapter: Any, policy: BatchedPolicyV2, *,
                 occupancy: Any | None = None,
                 book: BatchedEpisodeBook | None = None) -> None:
        if not isinstance(policy, BatchedPolicyV2):
            raise TypeError(f"policy must be a BatchedPolicyV2, got {type(policy).__name__}")
        if not hasattr(prediction_adapter, "available_dates") or not hasattr(
                prediction_adapter, "predictions_for_date"):
            raise ValueError("prediction_adapter must expose available_dates / predictions_for_date")
        if occupancy is not None and not hasattr(occupancy, "occupied_codes"):
            raise ValueError("occupancy must be None or expose occupied_codes")
        self._adapter = prediction_adapter
        self._policy = policy
        self._occupancy = occupancy
        self._book = book if book is not None else BatchedEpisodeBook()
        self._signals: tuple[date, ...] = tuple(sorted(prediction_adapter.available_dates))
        self._index = {day: position for position, day in enumerate(self._signals)}
        self._rank_cache: dict[date, dict[str, int]] = {}
        self._seen_events: set[tuple[str, int]] = set()
        self._last_snapshot_seq = 0
        self._counters: dict[str, int] = {
            "buy_order_count": 0,
            "sell_order_count": 0,
            "cancelled_continuation_count": 0,
            "episode_deleted_after_reject": 0,
            "zero_request_waits": 0,
            "scaled_budget_count": 0,
            "exit_retry_count": 0,
            "carry_episode_count": 0,
            "episode_closed_after_flat": 0,
            "duplicate_event_count": 0,
            "stale_snapshot_count": 0,
        }

    # -- 只读属性 -------------------------------------------------------

    @property
    def policy(self) -> BatchedPolicyV2:
        return self._policy

    @property
    def book(self) -> BatchedEpisodeBook:
        return self._book

    @property
    def counters(self) -> dict[str, int]:
        return dict(self._counters)

    @property
    def _order_seq(self) -> int:
        """book 级 order 计数器的只读视图（身份状态不在实例上）。"""
        return self._book.order_seq

    @property
    def _episode_cycle(self) -> dict[str, int]:
        """book 级 episode 轮次表的只读视图（身份状态不在实例上）。"""
        return self._book.episode_cycle

    # -- 名次 -----------------------------------------------------------

    def _ranks(self, day: date) -> dict[str, int]:
        cached = self._rank_cache.get(day)
        if cached is not None:
            return cached
        ranked = sorted(self._adapter.predictions_for_date(day),
                        key=lambda pred: (-pred.value, pred.instrument_id))
        ranks = {pred.instrument_id: position for position, pred in enumerate(ranked, 1)}
        self._rank_cache[day] = ranks
        return ranks

    # -- 主入口 ---------------------------------------------------------

    def orders_for(self, *, trading_date: date, signal_time: datetime,
                   account: Any, market: Any) -> tuple[OrderIntent, ...]:
        """返回当日订单意图；卖单在前（core 也保证先卖后买，这里保持可读顺序）。"""
        del market  # 不预判价格：成交由 core 裁决（与 target 策略同纪律）
        ensure_calendar_date(trading_date, "trading_date")
        ensure_tz_aware(signal_time, "signal_time")
        if signal_time.date() != trading_date:
            raise ValueError(f"signal_time {signal_time!r} 与 trading_date {trading_date!r} 不一致")
        index = self._index.get(trading_date)
        if index is None:
            return ()
        # 策略回调的 account 是 AccountView：持仓事实进 book，成为唯一持仓来源
        self._book.on_snapshot(account)
        ranks = self._ranks(trading_date)
        self._reconcile(account)
        sells = self._exit_orders(index, ranks, account)
        buys = self._entry_orders(index, ranks, account)
        self._counters["sell_order_count"] += len(sells)
        self._counters["buy_order_count"] += len(buys)
        return (*sells, *buys)

    # -- 持仓视图（只走 AccountView） ------------------------------------

    @staticmethod
    def _held(account: Any, code: str) -> int:
        """``AccountView.positions[code].shares``；数值条目显式失败（不得走观察者形状）。"""
        position = account.positions.get(code)
        if position is None:
            return 0
        shares = getattr(position, "shares", None)
        if shares is None:
            raise TypeError(
                "account.positions values must expose .shares (AccountView/PositionSnapshot); "
                f"got {type(position).__name__} — observer-path AccountState positions are numeric")
        return max(int(shares), 0)

    @staticmethod
    def _locked(account: Any, code: str) -> int:
        locked = getattr(account, "locked", None)
        if not isinstance(locked, Mapping):
            return 0
        return max(int(locked.get(code, 0) or 0), 0)

    def _held_codes(self, account: Any) -> list[str]:
        return sorted(code for code in account.positions if self._held(account, code) > 0)

    def _next_order_id(self, episode: EpisodeState, side: str, tranche: int) -> str:
        """委托 book 级单调计数器：跨策略实例共享同一 book 时也不重复。"""
        return self._book.next_order_id(episode.episode_id, side, tranche)

    def _next_episode_id(self, code: str) -> str:
        """委托 book 级历史集合：跳过**所有**已用 id（含已关闭 episode），不复用。"""
        return self._book.next_episode_id(code, start=0)

    # -- 退出 -----------------------------------------------------------

    def _adopt_carry_episodes(self, account: Any) -> None:
        """为「有持仓但没有 episode」的代码建立 carry episode（跨折携带 / 送转上市）。

        为什么必须建 episode 而不是直接整仓卖出：``exit_tranches=2`` 的分片是
        **policy 语义**，不能因为「这只股票不是本轮买入的」就静默降级为一次性清仓
        （那会让 ``exit_tranches=2`` 在 carry 场景等价于 ``exit_tranches=1``）。
        carry episode 不产生任何建仓腿（``tranches_issued=0``），只走退出状态机；
        ``carry=True`` 标记来源，供证据与报告区分，不影响退出判定。
        """
        for code in self._held_codes(account):
            if self._book.episode(code) is not None:
                continue
            episode = self._book.open_episode(code, episode_id=self._next_episode_id(code))
            episode.carry = True
            episode.start_index = -1
            self._counters["carry_episode_count"] += 1

    def _exit_orders(self, index: int, ranks: Mapping[str, int], account: Any) -> list[OrderIntent]:
        policy = self._policy
        self._adopt_carry_episodes(account)
        orders: list[OrderIntent] = []
        for code in sorted(self._book.codes):
            episode = self._book.episode(code)
            assert episode is not None
            held = self._held(account, code)
            if held <= 0:
                continue
            rank = ranks.get(code, 0)
            if policy.exit_tranches <= 1:
                # 退化臂：逐日重判、无锁存、请求全部 held（不扣 locked；core 整单拒绝）
                if rank > policy.exit_rank:
                    orders.append(OrderIntent(instrument_id=code, side=Side.SELL, shares=held))
                continue
            if not episode.exit_started:
                if rank <= policy.exit_rank:
                    continue
                episode.begin_exit(index=index, held=held, tranches=policy.exit_tranches,
                                   lot_size=policy.lot_size)
            order = self._exit_tranche_order(episode, index, account, held)
            if order is not None:
                orders.append(order)
        return orders

    def _exit_tranche_order(self, episode: EpisodeState, index: int, account: Any,
                            held: int) -> OrderIntent | None:
        policy = self._policy
        if episode.exit_leg_a_target == 0:
            # 不足两手：A 腿不存在，当日直接进 B 腿；不设 leg_a_completed_index
            return self._exit_b_leg_order(episode, index, account, held)
        if episode.exit_filled_shares >= episode.exit_leg_a_target:
            if episode.exit_leg_a_completed_index is None:
                episode.exit_leg_a_completed_index = index
            return self._exit_b_leg_order(episode, index, account, held)
        if self._has_inflight_exit(episode):
            return None
        remaining = episode.exit_leg_a_target - episode.exit_filled_shares
        request = (remaining // policy.lot_size) * policy.lot_size
        request = min(request, max(held - self._locked(account, episode.code), 0))
        if request <= 0:
            self._counters["zero_request_waits"] += 1
            episode.zero_request_reason = self._classify_exit_zero(episode, account)
            return None
        if episode.exit_tranches_issued > 0:
            self._counters["exit_retry_count"] += 1
        order_id = self._next_order_id(episode, "exit", 0)
        self._book.note_exit_issue(episode.code, order_id, 0)
        return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=request,
                           episode_id=episode.episode_id, order_id=order_id)

    def _exit_b_leg_order(self, episode: EpisodeState, index: int, account: Any,
                          held: int) -> OrderIntent | None:
        policy = self._policy
        completed = episode.exit_leg_a_completed_index
        if episode.exit_leg_a_target > 0 and completed is not None:
            if index < completed + policy.exit_interval:
                return None
        if self._has_inflight_exit(episode):
            return None
        # B 腿：卖 min(held − locked, 全部剩余)，不再按整手截断（清仓可卖零股由 core 放行）
        request = max(held - self._locked(account, episode.code), 0)
        if request <= 0:
            self._counters["zero_request_waits"] += 1
            episode.zero_request_reason = self._classify_exit_zero(episode, account)
            return None
        order_id = self._next_order_id(episode, "exit", 1)
        self._book.note_exit_issue(episode.code, order_id, 1)
        return OrderIntent(instrument_id=episode.code, side=Side.SELL, shares=request,
                           episode_id=episode.episode_id, order_id=order_id)

    def _has_inflight_exit(self, episode: EpisodeState) -> bool:
        return any(episode.exit_terminal_status_of(order_id) is None
                   for order_id in episode.exit_order_ids)

    def _classify_exit_zero(self, episode: EpisodeState, account: Any) -> str:
        hold = self._book.hold_state(episode.code)
        lot_zero = self._held(account, episode.code) == 0
        decision = classify_zero_request(episode, hold, lot_zero=lot_zero)
        return decision.reason

    # -- 建仓 -----------------------------------------------------------

    def _entry_orders(self, index: int, ranks: Mapping[str, int],
                      account: Any) -> list[OrderIntent]:
        policy = self._policy
        pending: list[tuple[EpisodeState, int]] = []
        for code in sorted(self._book.codes):
            episode = self._book.episode(code)
            assert episode is not None
            if episode.abandoned or episode.exit_started:
                continue
            if episode.tranches_settled >= policy.tranches:
                continue
            if episode.tranches_issued > episode.tranches_settled:
                continue  # 有在途腿：core 无撤单，不得叠发（note F.3）
            tranche = episode.tranches_settled
            if tranche == 0:
                continue  # 首腿只在开仓当日产生（note B.3 #12）
            rank = ranks.get(code)
            if rank is None or rank > policy.entry_band:
                # 资格复核失败：取消尚未产生意图的剩余腿（已排程订单不可撤，note A.6 #5）
                self._counters["cancelled_continuation_count"] += policy.tranches - tranche
                episode.mark_abandoned()
                continue
            if index < episode.start_index + tranche * policy.interval:
                continue
            pending.append((episode, tranche))
        for episode in self._open_new_episodes(index, ranks, account):
            pending.append((episode, 0))
        return self._buy_orders(pending, account)

    def _occupied(self, account: Any) -> set[str]:
        occupied = set(self._held_codes(account))
        if self._occupancy is not None:
            occupied.update(self._occupancy.occupied_codes)
        occupied.update(self._book.codes)
        return occupied

    def _open_new_episodes(self, index: int, ranks: Mapping[str, int],
                           account: Any) -> list[EpisodeState]:
        policy = self._policy
        occupied = self._occupied(account)
        candidates: list[str] = []
        for code, rank in sorted(ranks.items(), key=lambda item: item[1]):
            if rank > policy.entry_band:
                break
            if len(occupied) >= policy.max_holdings:
                break
            if code in occupied:
                continue
            candidates.append(code)
            occupied.add(code)
        if not candidates:
            return []
        usable = float(getattr(account, "available_cash", 0.0)) * (1.0 - policy.cash_reserve)
        if not math.isfinite(usable) or usable <= 0.0:
            return []
        # 冻结开仓日额度：avail / n_new（v2 单笔预算同源，note A.5 #1）
        episode_target = usable / len(candidates)
        opened: list[EpisodeState] = []
        for code in candidates:
            episode = self._book.open_episode(code, episode_id=self._next_episode_id(code))
            episode.start_index = index
            episode.episode_target = episode_target
            opened.append(episode)
        return opened

    def _buy_orders(self, pending: Sequence[tuple[EpisodeState, int]],
                    account: Any) -> list[OrderIntent]:
        if not pending:
            return []
        policy = self._policy
        weights = policy.weights
        entries: list[tuple[EpisodeState, int, float]] = []
        for episode, tranche in pending:
            leg_target = episode.episode_target * weights[tranche]
            remaining = max(episode.episode_target - episode.spent_cash, 0.0)
            amount = min(leg_target, remaining)
            if amount <= 0.0:
                episode.zero_request_reason = "budget_exhausted"
                self._counters["zero_request_waits"] += 1
                continue
            entries.append((episode, tranche, amount))
        if not entries:
            return []
        usable = float(getattr(account, "available_cash", 0.0)) * (1.0 - policy.cash_reserve)
        if not math.isfinite(usable) or usable <= 0.0:
            for episode, _, _ in entries:
                episode.zero_request_reason = "no_available_cash"
            self._counters["zero_request_waits"] += len(entries)
            return []
        total = sum(amount for _, _, amount in entries)
        scale = 1.0
        if total > usable:
            scale = usable / total
            self._counters["scaled_budget_count"] += 1
        orders: list[OrderIntent] = []
        for episode, tranche, amount in entries:
            budget = amount * scale
            if budget <= 0.0:
                episode.zero_request_reason = "zero_budget"
                self._counters["zero_request_waits"] += 1
                continue
            order_id = self._next_order_id(episode, "buy", tranche)
            self._book.note_issue(episode.code, order_id, tranche)
            orders.append(OrderIntent(instrument_id=episode.code, side=Side.BUY,
                                      cash_amount=budget, episode_id=episode.episode_id,
                                      order_id=order_id))
        return orders

    # -- 收尾 -----------------------------------------------------------

    def _occupied_codes(self, account: Any | None = None) -> set[str]:
        """外部占用集 = 已上市持仓 ∪ ``occupancy.occupied_codes``（含未上市权益）。"""
        return self._externally_occupied(account)

    def _externally_occupied(self, account: Any | None) -> set[str]:
        """episode 之外的占用来源：已上市持仓 ∪ ``occupancy``（含未上市权益）。

        与 :meth:`_occupied`（名额计数用，内含 episode 自身）区分：判断「该 code 是否
        仍被任何**外部**事实占用」时不能把 episode 自己算进去，否则永远为真。
        """
        occupied: set[str] = set()
        if account is not None:
            occupied.update(self._held_codes(account))
        if self._occupancy is not None:
            occupied.update(self._occupancy.occupied_codes)
        return occupied

    def _reconcile(self, account: Any | None = None) -> None:
        """只在**明确证据**下删 episode；两个方向的边界都是硬约束。

        关闭需要同时满足（缺一不可）：

        1. 快照已知且 ``hold.is_flat``（无已上市持仓）；
        2. 该 code **不在** ``occupancy.occupied_codes``——未上市送转权益仍占名额，
           此时下一天权益可能转为持仓，必须保留 episode 与退出进度（note A.4 #2）；
        3. 无在途建仓腿（``tranches_issued <= tranches_settled``）且无在途退出腿；
        4. **不会再有新事件改变持仓或进度**：以下任一成立即可
           - ``tranches_settled >= tranches``：建仓腿全部结束；
           - ``abandoned``：剩余建仓腿已被取消（note A.6 #5），不会再发也不会结束；
           - ``carry``：carry episode 没有建仓腿，只有退出腿；
           - ``tranches_settled >= 1 and filled_shares == 0``：首腿零成交即终止
             （note A.6 #1）；
           - ``exit_started`` 且无在途退出腿：退出已走完。

        第 4 条必须显式认 ``abandoned`` / ``carry``：它们的剩余腿永远不会结束，
        只等 ``settled >= tranches`` 会永久占槽（P1 反例）。
        """
        policy = self._policy
        occupied = self._occupied_codes(account)
        for code in list(self._book.codes):
            episode = self._book.episode(code)
            assert episode is not None
            hold = self._book.hold_state(code)
            if not hold.known or not hold.is_flat:
                continue
            if code in occupied:
                continue  # 未上市权益仍占位：保留 episode 与退出进度
            if self._has_inflight_exit(episode):
                continue
            if episode.tranches_issued > episode.tranches_settled:
                continue  # 建仓腿在途：等回报，不删
            terminal_entry = (
                episode.tranches_settled >= policy.tranches
                or episode.abandoned
                or episode.carry
                or (episode.tranches_settled >= 1 and episode.filled_shares == 0)
                or episode.exit_started
            )
            if not terminal_entry:
                continue  # 仍在等后续建仓腿
            if episode.filled_shares == 0 and not episode.carry:
                self._counters["episode_deleted_after_reject"] += 1
                self._book.close_episode(code)
                continue
            self._counters["episode_closed_after_flat"] += 1
            self._book.close_episode(code)

    # -- 观察者入口（成交/终态是唯一推进点） ------------------------------

    def on_update(self, update: Any) -> None:
        """``ExecutionObserver`` 实现：FILL/TERMINAL 推进状态，其余只刷新快照。

        观察者路径的 ``update.post_state`` 是 ``AccountState``（数值持仓）；这里只把它
        交给 ``BatchedEpisodeBook.on_snapshot``（数值形状是允许的输入）。策略侧读取
        持仓仍只经 ``AccountView``（:meth:`_held`）。
        """
        from backtest_core.contracts.execution_feedback import ExecutionPhase

        # 全事件幂等：``event_id``/``sequence_no`` 是 core 的稳定键，且 SNAPSHOT 的
        # order_id/fill_id 都是 None，只有这对键能覆盖全部阶段。重复投递必须在**修改
        # 任何状态与快照之前**丢弃——否则旧 FILL 的 ``post_state`` 会把持仓回退，
        # 而 fill 计数因 fill_id 去重仍是正确的，形成「计数对、持仓错」的静默漂移。
        if self._is_duplicate_event(update):
            return
        phase = update.phase
        if phase is ExecutionPhase.FILL:
            self._apply_fill(update)
        elif phase is ExecutionPhase.TERMINAL:
            self._apply_terminal(update)
        self._apply_snapshot(update)

    def _apply_snapshot(self, update: Any) -> None:
        """按 ``sequence_no`` 单调推进持仓快照：晚到的旧快照不得回退持仓。

        core 的 ``sequence_no`` 在同一 run 内随每次回调严格递增，因此「序号更小」=
        「更早的事实」。仅按 ``event_id`` 去重不足以挡住「另一个更早事件晚到」的情形，
        这里补一层单调守卫（两者同时存在才完整）。
        """
        sequence_no = int(update.sequence_no)
        if sequence_no < self._last_snapshot_seq:
            self._counters["stale_snapshot_count"] += 1
            return
        self._last_snapshot_seq = sequence_no
        self._book.on_snapshot(update.post_state)

    def _is_duplicate_event(self, update: Any) -> bool:
        """按 ``(event_id, sequence_no)`` 去重；同一 event_id 不同序号视为矛盾并显式失败。"""
        event_id = getattr(update, "event_id", None)
        sequence_no = getattr(update, "sequence_no", None)
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError(f"execution update requires a non-empty event_id, got {event_id!r}")
        if isinstance(sequence_no, bool) or not isinstance(sequence_no, int):
            raise ValueError(  # noqa: TRY004
                f"execution update requires an int sequence_no, got {sequence_no!r}")
        key = (event_id, sequence_no)
        if key in self._seen_events:
            self._counters["duplicate_event_count"] += 1
            return True
        if any(existing_id == event_id for existing_id, _ in self._seen_events):
            raise ValueError(
                f"event_id {event_id!r} re-delivered with a different sequence_no "
                f"({sequence_no!r}); event identity is contradictory")
        self._seen_events.add(key)
        return False

    def _apply_fill(self, update: Any) -> None:
        trade = update.trade
        if trade is None:
            return
        if update.order_id is not None:
            code = self._book.code_for_order(update.order_id)
        else:
            code = None
        code = code or trade.instrument_id
        episode = self._book.episode(code)
        if episode is None:
            return
        fill_id = update.fill_id or f"{code}:{trade.side.value}:{update.sequence_no}"
        if trade.side is Side.BUY:
            if update.order_id is None:
                return  # 建仓腿必须可归因到订单，否则无法判定批次
            self._book.on_fill(order_id=update.order_id, fill_id=fill_id,
                               shares=int(trade.shares), code=code,
                               cash_delta=float(update.cash_delta))
            return
        self._book.on_exit_fill(order_id=update.order_id, fill_id=fill_id,
                                shares=int(trade.shares), code=code)
        self._mark_exit_leg_a_completed(episode, update.trading_date)

    def _mark_exit_leg_a_completed(self, episode: EpisodeState, trading_date: date) -> None:
        """A 腿达标索引 = **首次观测到达标的信号日**（note A.6 #9）。

        ``target == 0`` 表示 A 腿不存在，不设索引（当日直接进 B 腿）。填充发生在执行日
        开盘、当日信号之前，因此取该更新所属交易日的信号索引即「首个满足条件的信号日」。
        """
        if not episode.exit_started or episode.exit_leg_a_target <= 0:
            return
        if episode.exit_filled_shares < episode.exit_leg_a_target:
            return
        if episode.exit_leg_a_completed_index is not None:
            return
        index = self._index.get(trading_date)
        if index is not None:
            episode.exit_leg_a_completed_index = index

    def _apply_terminal(self, update: Any) -> None:
        order_id = update.order_id
        if order_id is None:
            return
        code = self._book.code_for_order(order_id)
        if code is None:
            return
        episode = self._book.episode(code)
        if episode is None:
            return
        status = update.order_status or "unknown"
        if episode.tranche_of(order_id) is not None:
            self._book.on_terminal(order_id, status, code=code)
        elif order_id in episode.exit_order_ids:
            self._book.on_exit_terminal(order_id, status, code=code)
