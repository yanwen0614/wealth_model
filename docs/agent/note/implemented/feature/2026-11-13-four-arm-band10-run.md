# Agent Note: 固定 F1 band10 开发四臂

Status: implemented — 固定 F1/band10 四臂已完成；runtime QG PASS限本次证据完整性，D经济判据#2 FAIL

## Problem

[四臂开发协议](../../proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md)保留 band100 的未来提案，
已关闭的 G-A 仅覆盖 F1/band10。需要在明确的身份范围内运行四臂，并保留原第二至四门的可计算证据。

## Decision

- 首轮固定 F1/v2/half_year/band10：A 为默认 target，target_size=100、sell_buffer=500。
- B 为买 3 批/卖 1 批；C 买 1 批/卖 2 批；D 买 3 批/卖 2 批。
- B/C/D 共同固定 interval=exit_interval=3、equal、exit_rank=600、cash_reserve=0、max_holdings=10、lot_size=100。
- 原 G-A 的预测、训练身份、core、运行源文件内容及执行 context 必须相同；未知漂移即停止，不把旧 PASS 套给新身份。
- 复用代码除 `walkforward_eval.py` 外须逐文件 SHA 相同。该文件仅允许旧 SHA `46829204…` 到基线 SHA `427aefba…` 的已知漂移：排除未被本驱动调用的 backtest_fold、summary/CLI 函数后，其余全部 AST 须相同；冻结 QG 必须核实这一覆盖评估，不宣称整文件一致。
- 新驱动和观察接线单独冻结审查。原 G-A 不重跑，不推出 tranches>1 的等价性。
- 每臂重新构造账户、策略、context，严格 A→B→C→D 串行；共同 raw/historical/CA-on/pretax。
- 复用既有 CPU guard、资源采样、origin/输入身份、Windows 文件锁与 SQL/context 构建；新产物仅 tmp/four_arm 与 tmp/four_arm_launch。
- 原 E.2 报同窗年化/超额/换手和五项政策触发计数；242 天年化、声明窗与 buffer 分开。
- 原 E.3 报 row-post、pre/post、daily-decision 三 scope 并集。首轮新空账户不覆盖跨折遗留持仓。
- 原 E.4 按 raw trade 单次聚合佣金、印花税、过户费和滑点，实测最低佣金绑定；不存在的字段不补零。
- 逐事件落盘策略决策/episode、回调、CA 全状态、订单、成交、全部收盘快照；WAIT/COMPLETE 仅报实际观察覆盖。
- band100、其他折和连续账户仍未由此验证，须单独评估准入和覆盖，不按本轮收益选择政策或追加参数。

## Alternatives considered

- 直接首跑 band100：未采用。它改变续建资格与候选带；当前最接近已证身份的是 band10，用户明确优先恢复此路径。
- 重写独立读取/归一化/执行引擎：未采用。既有 frozen-NPZ 驱动已有资源、锁与身份约束，复用更能保持共同输入。
- 重跑已闭 F1 退化门作为例行步骤：未采用。通过内容身份与 context 绑定复用证据；身份漂移时停止并重新评估。

## Consequences

这是已消费历史窗口上的开发比较，不是干净样本外结论；全部四臂同时报告，不按 test 择优。
原四臂 E.2–E.4 没有归零敏感性步骤；未计算时明确标出，不伪装为通过。
总体账面 6/10、归零 5/10；formal_actual=false，正式税后预算未关闭。consumer/seed/wheel 不是本路径的依赖。

## Verification

执行SHA `c5bb8e3`，成功generation `f1_band10_four_arm_c5bb8e3_exec_20261114_retry1`，owner child19752/exit0。
四臂各118日主窗、3日buffer；三scope观测并集峰10、超限0。runtime QG通过136,933项断言，校验child22628/exit0。
E.2仅F1采集完成、E.3仅F1观测状态通过、E.4仅F1成本披露完成；zero-request场景未出现，G-C仍NOT_VERIFIED。
完整结果、费用、身份差异及归档见[结果报告](../../../../research/halfyear_four_arm_f1_band10_20261114.md)。
