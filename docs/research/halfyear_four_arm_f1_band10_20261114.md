# F1 band10 开发四臂：真实账户结果与证据范围

固定 F1 的 A target、B 只分买、C 只分卖、D 两者均已真实完成，owner launcher 记录 **child exit0**。
独立 runtime QG 判定本次证据完整、一致；**D 的年化超额为负，经济判据 #2 FAIL**。
这不是全折或正式收入验收：本次仅是已消费历史窗口上的开发比较，不选择或淘汰臂，不把差异归因于纯分批机制。

## 执行身份、数据与范围

- 实际执行 SHA：`c5bb8e334d9ac0fbca1ff6bb1f9b1943c494c694`，基线 `2946dce`；后续文档提交不改写执行身份。
- generation：`f1_band10_four_arm_c5bb8e3_exec_20261114_retry1`；`F1 / v2 / half_year`，raw 原始价、历史费用、CA-on、pretax。
- launcher child PID **19752**，实际 Python 后代 **23556**；2026-11-14 **01:05:29.728～01:37:15.059 +08:00**，耗时 **31分45.330秒**。
- 固定 CPU/frozen-NPZ，无训练或模型推理；现有 core **0.1.3**，未升级环境或 wheel。初始资金 **1,000,000元**。
- 声明主窗 **2020-10-01～2021-03-31**；实际主窗 NAV **2020-10-09～2021-03-31，共118日**，年化指数为 **242/117**。
- anchor **2020-09-30**；buffer 单列 **2021-04-01、04-02、04-06**。每臂共122个收盘 snapshot，buffer不并入主窗收益或换手。
- 输入缓存：主仓 `logs/walkforward_v2_halfyear_fullcalendar/F1/preds.npz`，451,050行；标签为 excess 且部分缺失，表中收益来自真实账户 NAV，不把 `true_ret` 当绝对收益。
- preds SHA256：`ff8aecf2822408008948d6a010ce33ffb8d19b881beccd787599cd4c4446a3ea`。
- checkpoint：`logs/walkforward_v2_halfyear/F1/run_s42/best_model.pth`；SHA256 `232367cc5ab8edab1a539b1d0eec8b1ad401658a307fc16ad356dbd9e3aa2f45`。
- 原始行情 `Z:/dev/kline/day`，状态/公司行动 `Z:/dev/quant_data_dev.db`，指数 `Z:/prd/kline_index/day`，基准 **000300.SH**。
  consumer使用drive access，canonical UNC用于内容身份和锁；四臂重建的context完全相同，并匹配已绑定G-A。

| 臂 | 实际构造路径 | 买批数 / 卖批数 |
|---|---|---:|
| A | 默认 target，`strategy_factory=None`，`target_size=100 / sell_buffer=500` | 默认单次 |
| B | `batched_v2.BatchedOrdersStrategy / BatchedPolicyV2` | 3 / 1 |
| C | 同上 | 1 / 2 |
| D | 同上 | 3 / 2 |

B/C/D共同为 `entry_band=10 / exit_rank=600 / interval=exit_interval=3 / equal / cash_reserve=0 / max_holdings=10 / lot_size=100`，
并显式 `portfolio_top_n=100`。A 的 target_size 与分批 entry_band 的语义不能混为一谈；比较对象是完整政策。
旧 §8 的 `BatchedOrderStrategy`、exit20、cash0.005 与16+3网格独立，本结果不覆盖它们。
选择范围与理由见[执行决策 note](../agent/note/implemented/feature/2026-11-13-four-arm-band10-run.md)。

## 四臂全部结果

同期沪深300声明窗累计 **+7.844658%**、年化 **+16.906838%**；超额为策略年化减基准年化。
换手为 core 主窗指标，单位为比率，不含buffer。金额和指标展示经过舍入，原始浮点见产物。

| 臂 | 累计收益 | 年化收益 | 年化超额 | 最大回撤 | 换手 |
|---|---:|---:|---:|---:|---:|
| A | +17.346441% | +39.216248% | +22.309410pp | 14.992923% | 5.506569 |
| B | +17.443144% | +39.453648% | +22.546810pp | 22.774389% | 5.002004 |
| C | +16.392655% | +36.885952% | +19.979114pp | 22.287539% | 5.626702 |
| D | +1.035977% | +2.154650% | **−14.752187pp** | 32.267423% | 4.501378 |

本折B较A的年化多0.237400pp、最大回撤多7.781465pp；C/D不形成对A的收益与回撤同时改善。
这些是单折完整政策的描述性差异，不产生晋级、机制归因或跨折结论。A的118日NAV另经独立审计与已闭G-A逐位比较，IEEE位模式全部相同。

## 成交、并集与政策观察

每臂orders/submitted/terminal、raw↔parquet精确多重集、ledger fill↔raw含身份字段均独立核验；fill与匿名来源完整消费。
三scope均非空、覆盖122日，`positions + locked + unlisted_entitlements` 并集峰值10、超限0。

| 臂 | 主窗 fill / locked / skipped | buffer fill | 全部 raw / fill | row-post / pre+post / daily 状态数 |
|---|---:|---:|---:|---:|
| A | 106 / 1 / 0 | 10 | 117 / 116 | 594 / 1188 / 122 |
| B | 147 / 1 / 3 | 10 | 161 / 157 | 723 / 1446 / 122 |
| C | 137 / 1 / 0 | 9 | 147 / 146 | 684 / 1368 / 122 |
| D | 175 / 1 / 4 | 9 | 189 / 184 | 806 / 1612 / 122 |

locked均为实际 `limit_down`，skipped均为 `zero_lot`。B/C/D observer回调分别723/684/806次，结束duplicate/stale均0；
实际类、policy、同实例occupancy/delegate均有身份记录。A只声明默认工厂，不冒称捕获其运行时类。

| 臂 | frozen_target_days | 续建取消 | 缩放决策日 / 118 | 拒单后误删episode | exit_lock_days | exit_retry |
|---|---:|---:|---:|---:|---:|---:|
| B | 102 | 68 | 15 | 0 | 0 | 0 |
| C | 37 | 0 | 0 | 0 | 98 | 1 |
| D | 89 | 57 | 15 | 0 | 98 | 1 |

`frozen_target_days`为仍有资金目标且未完成/放弃的非carry入场episode所在决策日数；缩放比例B/D为15/118=12.711864%。
exit_lock_days按决策后已锁定exit_started计日。四臂zero-request trace均为空，**G-C NOT_VERIFIED**；
C/D的exit_retry1及raw跌停锁单不证明T+1、跌停或停牌下的零单分类场景已验证。

## 历史费用与股息

以下单位为元，只聚合raw trade一次。现金费用=佣金+印花税+过户费；滑点已内嵌成交价，单列披露且不重复扣现金。
未被core暴露的其它费用不补0。最低佣金绑定按每笔成交的 `amount × rate < min_commission` 严格计数。

| 臂/窗口 | 成交额 | 佣金 | 印花税 | 过户费 | 现金费用 | 价内滑点 | 最低佣金绑定 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A main | 11,238,495 | 2,247.699000 | 5,123.120000 | 224.769900 | 7,595.588900 | 32,833 | 0 |
| A buffer | 1,172,837 | 234.567400 | 1,172.837000 | 23.456740 | 1,430.861140 | 1,789 | 0 |
| B main | 9,698,267 | 1,991.863400 | 4,376.730000 | 193.965340 | 6,562.558740 | 26,051 | 22 |
| B buffer | 1,122,593 | 227.921800 | 1,122.593000 | 22.451860 | 1,372.966660 | 1,349 | 1 |
| C main | 10,854,959 | 2,193.169200 | 4,938.181000 | 217.099180 | 7,348.449380 | 32,613 | 19 |
| C buffer | 1,156,240 | 231.248000 | 1,156.240000 | 23.124800 | 1,410.612800 | 1,940 | 0 |
| D main | 8,078,316 | 1,748.497200 | 3,583.170000 | 161.566320 | 5,493.233520 | 20,440 | 62 |
| D buffer | 927,907 | 185.967400 | 927.907000 | 18.558140 | 1,132.432540 | 1,263 | 1 |

股息按snapshot累计paid增量统计：主窗毛股息A=440、B=480、C=D=0元；buffer均0。
本次core记录的withheld均0，属于pretax路径，不是已实现差别化股息税或真实税后资金预算。

## 身份门、资源与独立核验

原G-A仅覆盖 `6dbdf52/F1/band10`。本次绑定相同预测/checkpoint/core及运行工作集，3952个现存源文件句柄被持有；
access/canonical映射和内容身份在消费前后校验。11个复用文件相同；`walkforward_eval.py` 仅允许精确旧/新SHA对，
排除未调用的backtest/summary/CLI函数后其余AST相同，覆盖评估已独立审核，不声称整文件相同。

| 真实请求 | owner child / exit | 结果 |
|---|---|---|
| `f1_band10_four_arm_c5bb8e3_exec_20261114` | 8588 / 1 | ERROR/INCOMPLETE；三次可用RAM最低2.578491GiB，账户前资源STOP，A–D无结果 |
| `f1_band10_four_arm_c5bb8e3_exec_20261114_retry1` | 19752 / 0 | PASS/COMPLETE；原4GiB门未改，三次实际4.169979/4.163578/4.117313GiB |

自有12个、seed owner 27个已退役终端逐个核对退出台账后关闭，保留receipt；未杀用户App、timer或其它owner任务。
两个generation互不覆盖；默认dry另为NOT_EXECUTED。成功运行CPU guard established/restored均true、violations为空，
可用性探测1次；GPU仅诊断，未声明idle。退出码来自launcher持有的child，不来自pane状态。

独立runtime QG：`ses_e2a386899ffeaIRJ1ltb3KPcQb / msg_1d60bec76001wHdalY5Mtc21ZC`，
标准库+PyArrow校验 **136,933项断言**，未导入Torch；校验child **22628 / exit0**。
它核验了65个producer载荷 **156,823,492 B**、全部文件SHA、A对旧G-A的118日NAV位模式、各臂指标/事件/费用/并集/context/CPU记录。
早期审计尝试是审计诊断，不是producer失败。状态分别为：

- **E.2 `COMPLETE_F1_ONLY`**；**E.3 `PASS_OBSERVED_F1_STATES_ONLY`**；**E.4 `COMPLETE_F1_COST_DISCLOSURE`**。
- **G-C `NOT_VERIFIED`**；正式税后#1、源数据PIT、跨折carry、稳定性、其他折和归零敏感性未由本次关闭。
- 审计未重读远端市场全集、SQL或指数价格；源不变性结论限锁定记录与冻结runner，超额核对使用保存的声明窗基准。

## 存证与当前结论

归档根：`D:\code\cnn_evidence\halfyear_four_arm_f1_band10_20261114`。
**466个载荷 / 164,399,223 B，含清单467文件**；457组source→archive字节/SHA核验，坏项0。
`SHA256SUMS.csv` 的SHA256为 `d6f534aacb04c4544dd7dbd3b186a014487fd719158b06f0c8466cb3bce4c6fd`。
producer自己的manifest SHA为 `67835ead0f5118c0fd12c4476e2ff7b91f20a3f3244a206cb5ac5b41ed8b2657`，只覆盖该generation的65个载荷；
归档清单覆盖整个归档，排除清单自身。`provenance/source_map.json` 只列真实复制来源，生成元数据不冒充source copy。

成功/失败/dry、owner台账、QG原文/校验器/输出、12+27清理证据、c5实际源码与base差异、core0.1.3显式39份源码/wheel均保存。
seed清理含141份receipt证据及30屏幕。依赖版本与声明文件SHA有记录，不冒充全环境字节证明。
训练权重、NPZ、训练parquet及远端3952市场文件仅保存已有真实身份引用，未复制或重新哈希全集；`.venv`链接未遍历。
归档源码快照属于c5；后续Markdown移动或提交不倒写run SHA，不要求旧快照继续等于变化后的live文档。

完整四臂结果已披露，**D本折跑输基准**；不按结果选臂，不将本次采集PASS计作收入PASS。
整体half_year验收仍为**账面6/10、归零5/10，formal_actual=false**。band100仍为[独立提案](../agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md)，
旧§8策略族与其他折均不继承本次覆盖。
