# 隔离权益冲突：全生命周期持仓暴露核查（2026-11-06）

回答一个问题：八折回测中被隔离（`no_entitlement_generated`）的 58 条权益冲突事件，
是否真的没有触及实际持仓？「不入账」不等于安全——可能漏掉本应获得的权益。

## 1. 结论

**在本次旧 D0 主档账户及已核查的事件日期假设下，未发现隔离事件的持仓暴露。**
覆盖 D0 八折主档（target 100/500）。

| 折 | 隔离事件 | 全生命周期有暴露 | 判定分布 |
|---|---|---|---|
| F1 | 8 | 0 | `no_position_ever` × 8 |
| F2 | 4 | 0 | `no_position_ever` × 4 |
| F3 | 5 | 0 | `no_position_ever` × 5 |
| F4 | 5 | 0 | `no_position_ever` × 5 |
| F5 | 5 | 0 | `no_position_ever` × 5 |
| F6 | 15 | 0 | `no_position_ever` × 15 |
| F7 | 8 | 0 | `no_position_ever` × 7 + `not_held_in_lifecycle` × 1 |
| F8 | 8 | 0 | `no_position_ever` × 8 |
| **合计** | **58** | **0** | — |

**边界（必须严格遵守）**：

1. 本结论限定于「D0 八折主档 target 100/500 的**旧账户实际持仓路径**」。
   不外推到其他参数档、其他协议、其他 seed。
2. **不外推为「未来任何公司行动已获数学保证」**，也不称「完整生命周期闭环」。
3. **完整日历重推理会改变持仓路径，新账户必须重新做暴露检查**，
   不能沿用本次 58 条零暴露的结论。连续账户还需独立检查跨折带入的权益。
4. 两个口径假设（见 §2）在**有源记录时应替换为实际登记/支付/上市日**；
   本次未逐条取源记录，因此结论按「已核查的事件日期假设下」限定。
5. 本次核查的是**是否触及持仓**，不是**冲突本身的会计处理是否正确**。

## 2. 核查口径（完整生命周期，不是只看除权日）

按 review 2026-11-06 要求，不能因为「除权日前已经卖掉」就自动判为无暴露：

1. **权利按登记日确定**：登记日 = 除权日前最后一个交易日（**口径假设**，
   有源记录时应取实际登记日）。登记日持有即享有权益，即使除权日前已卖出。
2. **追踪全区间**：登记日 → 除权 → 应收 → 支付 → 上市，取除权日后
   30 个日历日作为观察上界（**经验假设，不是数学上界**；有源记录时应取实际
   支付/上市日，缺失则标未验证而非用固定值关闭）。
3. **三种暴露判定**（任一命中即判 `EXPOSED`）：
   - `entitled_on_registration`：登记日持有 → 享有权益
   - `held_on_ex_date_only`：除权日持有（登记日不在快照内的兜底）
   - `held_in_lifecycle_window`：生命周期窗口内任一日持有
4. 只有「事件日期在窗口内但**从未持有**」才判 `no_position_ever`。

显式假设（写入 `exposure.json` 顶层）：
- `assumption_registration_day = "除权日前最后一个交易日"`
- `assumption_cash_payment_horizon_days = 30`

**未覆盖**：未上市权益、应收科目、账户边界内的权益口径。当前只读账户可见
`positions`，因此「有暴露但权益尚未上市」的场景可能只能通过登记日股数间接反映。
完整结论需要补核这三项。

## 3. 唯一一条非「从未持有」的事件

F7 `603007.SH`，除权日 2024-12-26，登记日 2024-12-25：
- 持仓期 2024-10-09 ~ 2024-10-28
- 登记日股数 0，除权日股数 0
- 判决 `not_held_in_lifecycle`：持仓期与权益生命周期**相隔约两个月，无交集**

因此仍是零暴露，只是分类上不是「从未持有过该股」，而是「持有过但与本次权益无关」。

## 4. 复现

```powershell
uv run --project . python -m scripts.research.isolated_equity_exposure `
  --out-root logs/isolated_equity_exposure
```

产物：`logs/isolated_equity_exposure/exposure.json`（每折逐条明细：
`shares_on_registration_day` / `shares_on_ex_date` / `cash_pretax_entitlement` /
`share_entitlement_upper` / `verdict` / `exposure`）。

脚本：`scripts/research/isolated_equity_exposure.py`（只读，复用
`walkforward_eval.build_fold_execution_context` 与 `_run_fold_backtest`）。

## 5. 与既有结论的关系

- 与 F1 归因报告的「F1 无权益暴露（58 条隔离事件零命中）」一致，本核查把该结论
  从 F1 单折扩展到八折。
- **不改变**「58 条冲突未逐条人工复核受益范围」这一事实：本次核查的是
  **是否触及持仓**，不是**冲突本身的会计处理是否正确**。
  重整管理人（25 条）/普通股股东（33 条）的受益范围认定仍需人工复核，
  但那属于「即使持仓也如何入账」的问题，与「是否漏记权益」正交。
- 税务仍为税前，`dividend_tax_status="pretax"` 未变。
