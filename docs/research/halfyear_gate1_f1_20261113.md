# half_year F1 固定退化门结果

固定 F1 的 A target vs A_deg/band10 已完成：真实 child exit **0**，verdict **PASS / COMPLETE**。
G-A 当前完成 **1 折**；B/C/D、band100 与其他折未由本结果验证，四臂本身仍为 proposed。
独立运行证据验收为 PASS（记录 `msg_1d499ad610010208cqMXAtmpHZ`）；另行巡检复核 NAV bits、归档及 source 对应均通过。

## 身份与固定范围

- 源执行提交：`6dbdf5230b8d2c54a44dea1e1e82ef8d5542b7c1`；后续文档提交不是该次执行身份。
- Generation：`f1_gate1_exec_6dbdf52_20261113_102527_d439e8c5`。
- 协议：`F1 / v2 / half_year`；child PID `22992`，launcher 持有进程对象记录 `child_exit_code=0`。
- 时间：2026-11-13 10:25:29～10:54:01 UTC；pane exit 不作为 child exit 来源。
- A：默认 target 路径，`strategy_factory=None`，`target_size=100 / sell_buffer=500`；未冒称捕获其运行时类。
- A_deg：实际捕获 `batched_v2.BatchedOrdersStrategy / BatchedPolicyV2`，delegate/occupancy 同实例断言通过。
- A_deg policy：`tranches=exit_tranches=1`，`interval=exit_interval=3`，`weight_mode=equal`，
  `entry_band=10 / exit_rank=600 / cash_reserve=0 / max_holdings=10 / lot_size=100 / portfolio_top_n=100`。
- 执行口径：raw、historical fees、CA on、pretax、初始资金 1,000,000；CPU frozen-NPZ，无模型推理。

## 逐日逐笔证据

| 每臂项目 | A | A_deg |
|---|---:|---:|
| 主窗 NAV | 118 | 118 |
| 订单 / submitted | 117 | 117 |
| raw trade 事件 | 117 | 117 |
| filled / 零股 locked | 116 / 1 | 116 / 1 |
| ledger 行 / 日期 | 594 / 122 | 594 / 122 |
| 关联订单 / raw trade | 117 / 117 | 117 / 117 |
| 未消费 fill / 匿名来源额度 | 0 / 0 | 0 / 0 |

118 日 NAV 位模式相同；117 条 trade 多重集相同，两臂 raw↔parquet 自检通过，无失配。
58 买 + 59 卖意图相同，覆盖 72 个有意图执行日；另有 50 个明确空订单日。
候选带比较覆盖 118/118 日，无缺日/失配；42 日 slots>0 且候选非空。
A_deg 实际回调 594 次，duplicate/stale 均为 0。
相同的 locked 事件为 `002592.SZ` 卖出：2021-03-09 信号、03-10 执行，`limit_down`，0 股。

| 两臂各自的 union scope | 状态数 | 峰值 | 超过 10 |
|---|---:|---:|---:|
| row post | 594 | 10 | 0 |
| 全部 pre/post | 1188 | 10 | 0 |
| daily decision | 122 | 10 | 0 |

三 scope 均 validity=ok、非空。声明窗为 2020-10-01～2021-03-31，实际主窗 NAV 为
2020-10-09～2021-03-31（118 日）；锚点 2020-09-30，buffer 为 2021-04-01、04-02、04-06。
每臂 raw 事件按执行日分为主窗 107、buffer 10；buffer 不并入主窗 NAV。

## CPU、输入与查询边界

CPU guard established/restored 均 true、violations 为空；允许的可用性探测 1 次。
3952 个现存源文件句柄锁取得，内容及 access/canonical 映射复核完成；两臂 context 相同。
StatusDb consumer 使用 `Z:\dev\quant_data_dev.db`，物理身份为原 UNC；无 URI/权限/锁失败。
锁内读取名册 54456 行（3310/3949 个请求代码有行）、装配公司行动 75 个事件。
这只覆盖本次**存在但内容为空的 WAL**，不推广至活跃 WAL；稀疏名册正式 PIT 仍为 `hypothesis_only`。

## 产物与保全

源根：`D:\code\cnn_wt_halfyear_gate1\tmp\halfyear_gate1\<generation>`；launcher 同级位于 `halfyear_gate1_launch`。
归档：`D:\code\cnn_evidence\halfyear_gate1_f1_20261113`，保留 verdict/comparison、两臂流水、三 scope、身份和 launcher。
100 载荷 / 8,874,442 B；含清单共 101 文件 / 8,889,234 B。94 个复制来源与存活 source 一致，其余 6 个为归档说明/核验产物。
巡检确认坏项 0；`SHA256SUMS.csv` SHA 为 `1cfc463fb6a59ff969ef1d08140e1a20c9a605669cf56a17622fd0cbefd29464`。
3952 个市场源文件仅引用已有 content manifest，未复制，也未为归档重哈希远端全集；checkpoint/preds 保留 SHA 引用。

旧证据原名保留且不计入本次成功：`qg_f1_dry_20261113_1349_d8a29f` 属 `4d670ae` 准备、无 launcher；
`f1_gate1_exec_78ce645_20261113_062629_f93ce989` 为资源拒绝，
`f1_gate1_exec_b98feb2_20261113_092656_44100044` 为 UNC URI 错误，两者均 child 1 / ERROR。

本结果不改变整体 half_year 十折账面 6/10、归零 5/10；不关闭正式税后 #1，不是通用无未来函数证明或新策略收益达标。
政策与后续覆盖边界见[开发协议](../agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md)、
[实现身份](../agent/note/proposed/feature/2026-11-13-batched-implementation-identity.md)；当前 CLI 见[脚本说明](../../scripts/research/README.md)。
