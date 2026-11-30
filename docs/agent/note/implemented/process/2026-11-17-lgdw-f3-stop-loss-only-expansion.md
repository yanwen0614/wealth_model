# Agent Note: LGDW单F3停止loss-only扩折

Status: implemented — 单F3已正式接收；按预先分支停止本配置扩折，不调阈值

## Problem

loss-only双弱退出在一个已burnt开发F3中产生真实干预，但策略绝对收益仍负。正基准超额和相对T3小幅减亏不能代替自身非负目标，也不能据单格机制证据扩成完整策略成功。

## Decision

[main账户接收](/D:/code/cnn_evidence/LGDW_F3_execution_ready_20261117_0001/MAIN_ACCOUNT_ACCEPTANCE_0001.json)确认 `7e729f907426d71b09ced012e922ab5ecdc17c7d` / `LGDW:F3` / `a0001`：技术PASS、机制PASS、经济FAIL；其绑定独审报告SHA为 `1e437ffc4388a55f0d3a43f3f115e4f9f77d0211b5be8893c6e16eb54c7aba26`。以下主窗数字只引用已接收metadata，不重新读取账户载荷。

| 主窗事实 | 已接收值及范围 |
|---|---|
| 窗口 | 2021-10-08～2022-03-31，119日/118期；buffer不计成功比较 |
| 初始资金→期末NAV | 1,000,000→894,225.00928；余仓仍是资产，不折成已实现现金 |
| 策略总收益 | −10.577499072% |
| 同期HS300总收益 | −14.347922508% |
| 相对T3/a0002总收益差 | +0.092436674个百分点，仅属观察到的政策比较，不识别局部因果收益贡献 |
| 占用 | exported snapshots/recorded union峰值10、无已导出违例；完整pending峰UNKNOWN，不宣称全约束重放已通过 |

本次按预先经济FAIL分支停止这一loss-only配置的扩折，不调PnL阈值、不重开旧网格，不自动重试或跑十折。它是单F3停止决定，不是“三个不同fold失败”的futility条件，也不否证所有动态或学习策略。

## Alternatives considered

- 按有干预且经济PASS分支推进后续覆盖：本次未满足自身非负门，不能套用该分支或自动授权新节点。
- 用正超额/减亏改判盈利，或失败后调阈值重搜：会改变预先目标与配置，故不采用；技术和机制PASS仍按其原范围保留。

## Consequences

pretax、`formal_actual=false`、历史PIT、正式税后、稳定性及干净OOS限制保留，整体目标未达。真实输入接受见[companion主接收](/D:/code/cnn_evidence/LGDW_P2_companion_revision_20261117_0001/MAIN_INPUT_ACCEPTANCE_0001.json)，其[closure范围](2026-11-17-metadata-p2-closure-scope.md)仅held＋observed；旧operator失败、UNKNOWN和actual IO aggregate未知不被账户完成抹除。

旧H/plan/refs、原失败和冻结证据不回写；本决定不授任何后继账户、代码或训练。独立学习研究按自身限定范围推进，不能将本单格失败包装成学习已被否证，也不把工程preflight当成模型或真实训练成功。
