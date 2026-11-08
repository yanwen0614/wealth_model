# 建仓预算分母（fixed_nav）单因素实验 — 预注册

日期：2026-11-08　状态：**预注册已冻结，结果未揭晓前写入**

## 1. 动机（已验证的机制事实）

`backtest/cnn_adapter/target_strategy.py` 冻结主档的建仓预算是：

```python
budget = available_cash / len(candidates)
```

**它不是「每只 10% NAV」，而是「把全部可用现金均分给当日候选」。**
由此可推出并已实测复核（`docs/research/weight_drift_20261108.md` §2.7）：

```
单笔投入占 NAV ≈ 前一日可用现金 / (候选数 × 前一日 NAV)
```

- 复算 corr **0.8965**、残差中位 **0.00064**（占比 std 0.01758）
- 同日各笔占 NAV 极差中位 **0.0000**（共用同一 `budget`）
- 直接后果：**现金充裕时单笔超配（>10%），现金紧张时低配（<10%）**
- 建仓权重偏离解释了持有期漂移方差的 **85.6%**

这不是猜测，是代码事实 + 数据复算。

## 2. 处理组定义（跑前冻结）

| 组 | 规则 |
|---|---|
| `baseline_actual` | 现行：`budget = available_cash / len(candidates)` |
| `fixed_nav` | `budget = min(NAV / max_holdings, available_cash / slots)`，`slots = 10 − 已占用` |

`fixed_nav` 的语义：
- 目标单元 = `NAV / 10`（目标等权 10%，与计划 §7 的 W1 目标一致）
- 但**受可用现金与空槽封顶**，不借款、不预支未成交卖单
- 与候选家数**无关**：候选少于空槽时剩余槽位留作现金
- 不再把「全部可用现金」压到当日少数候选上

## 3. 冻结不动的部分

- 同一 `preds.npz`（`logs/walkforward_d0_fullcalendar/`，seed=42，不重训）
- 同一 `BUY_BAND=100` / `SELL_BUFFER=500`（退出阈值 600）
- 同一费用模式 `historical`、滑点、执行日历、公司行动、`st_policy=roster`
- 同一 `_MAX_HOLDINGS=10` 硬约束
- 同一八折切分与评估口径（完整日历）

**这是纯回测单因素对照，不涉及任何训练。**

## 4. 主判据（与 §5 一致，跑前冻结）

沿用 `scripts/research/walkforward_eval.py` 的验收口径，八折 F1–F8：

1. **收益非负折数**（需 ≥7/8 才可能晋级）
2. **超额为正折数**（同窗基准，需 ≥7/8）
3. **联合通过折数**（收益非负 ∧ 超额为正 ∧ 持仓 ≤10，需 ≥7/8）

同时报告（不单独构成晋级理由）：
- 均超额（去最好折）
- 负超额折数（≤3）
- 费用、买入笔数、峰值占用
- 现金占比（`fixed_nav` 可能提高现金拖累，需明确量化）

## 5. 预先声明的解释边界

1. **「权重更接近 10%」不是成功标准。** 只有当收益与超额同步改善才算晋级。
2. **`fixed_nav` 可能降低资金利用率**：目标单元 `NAV/10` 在现金不足时会缩单，
   在候选不足时会留现金。若收益不变而现金占比上升，属**未改善**。
3. **单折结果不得择优。** 必须八折全部落盘后才判定。
4. **不按 F1/F5 收益反向调阈值。** 本实验只有一个处理组，没有阈值网格。
5. **不宣称原 F（W1/W2）已通过。** 本实验只检验「建仓预算分母」这一个因素，
   与 W1 的 ±3pp 持有期再平衡是**不同机制**。

## 6. 晋级与停止规则

- 若 `fixed_nav` 联合通过 **≥7/8** 且均超额为正 → 记录为候选，进入稳健性检验
- 若联合通过 **≤5/8**（不优于基线）→ **停止**，不再扩预算参数网格
- 介于两者之间 → 如实报告，不晋级，不开新网格

## 7. 产物

| 路径 | 内容 |
|---|---|
| `tmp/entry_budget_run.py` | 实验脚本（只回测） |
| `logs/entry_budget/F1..F8.json` | 每折两组明细 + 与冻结 D0 的逐位核对 |
| `logs/entry_budget/matrix.csv` | 八折 × 2 组汇总 |
| `docs/research/entry_budget_fixed_nav_20261108.md` | 结果报告 |

## 8. 基线可复现性自证

脚本对每折核对 `baseline_actual.total_return` 与
`logs/walkforward_d0_fullcalendar_bt/{fold}/backtest.json` 的
`primary.target.total_return`，要求 `abs(diff) < 1e-12`，否则记
`frozen_match=false`。**F5 已验证 `frozen_match=true`**（−0.15892973947 逐位一致）。
