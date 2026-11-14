# half_year band10 固定四臂：当前结果索引

观测冻结：**2026-11-14 10:38 +08:00 授权证据窗口**。F1–F3 四臂执行、独立审计及整包消费已闭环；F4 仅 GA/A 已闭环，BCD 正在运行、未验；F5–F10 尚未运行。本页只汇总指定小报告与 receipt，不代表实时执行状态。

固定研究为十折 × 四臂 **40 格**，每臂分母恒为 **10**；缺失格不填 0，不以已完成折为分母给总体晋级结论，也不从各折选最佳政策。旧 `9ed3760` namespace 不计新增折。完整性通过与经济通过分别披露。

## 政策与身份

共同科学口径：`v2 / half_year / seed42 / band10 / exit600 / cash0 / cap10 / lot100 / core0.1.3 / raw / historical / CA-on / pretax`，**`formal_actual=false`**。A 为默认 target100/500；B 买3/卖1、C 买1/卖2、D 买3/卖2。B/C/D 的 `interval=exit_interval=3`，单位为**交易日**；已有跨日续建、现金预算、整手和成交反馈，不是日内分3批。比较对象为完整固定政策。

- F1 实际执行 `c5bb8e334d9ac0fbca1ff6bb1f9b1943c494c694`，详细结果及身份边界见 [F1 报告](halfyear_four_arm_f1_band10_20261114.md)。
- F2–F10 计划执行 H：`7da388071b8d58eeccf1ae281b4f2d7a1c103ea4`；本页已有执行证据限 F2/F3 四臂与 F4 GA。
- plan semantic SHA256：`e687befe7e8dc517343802dd9c50bec89e5a058d4978506e4e93f1793d00dd8b`；exact-file SHA256：`018f2a42da16b439ef7b5957785b1a9576cc5c04adf4b89278d53a28e929d0ad`。
- 各折 checkpoint/训练身份独立保留；不宣称40格同执行快照或十折训练同 HEAD。政策与引用规则见 [implemented 逐折决策](../agent/note/implemented/feature/2026-11-14-four-arm-folds.md)。

## 完成范围与真实退出记录

以下 PID/exit 均转录自已封存报告或 receipt；A_deg 是退化门辅助账户，不计为第五臂。F2/F3 的 A 来自同折 GA，BCD 来自各自四臂根。

| 覆盖 | producer 执行完成 | 独立 audit | 整包 consumer | 经济结果 A/B/C/D |
|---|---|---|---|---|
| F1 ABCD | child19752 / exit0 | child22628 / exit0，完整一致 | F1 报告记录完整消费并闭环 | PASS / PASS / PASS / FAIL |
| F2 ABCD | GA29024、BCD26268，均 exit0 | child23436 / exit0，观测产物 PASS | owner26972 / exit0，新 receipt 闭项 | PASS / PASS / PASS / PASS |
| F3 ABCD | GA3336、BCD22268，均 exit0 | child25492 / exit0，观测产物 PASS | owner26060 / exit0，新 receipt 闭项 | FAIL / FAIL / FAIL / FAIL |
| F4 GA_ONLY | GA12412 / exit0 | child28376 / exit0，仅 GA PASS | owner26060 / exit0，仅 F4 GA 消费闭环 | A PASS；BCD 未验 |
| F4 BCD | 运行中，未验 | 未验 | 未验 | 缺失 |
| F5–F10 ABCD | 未运行 | 未验 | 未验 | 缺失 |

F2/F3 原审计报告及 `ARCHIVE_RECEIPT.json` 的 consumer **PENDING** 是其封存时状态，保持原文；当前闭项由各自独立的 `full_consumer.../RECEIPT.json` 补足。F2 receipt 明示 owner26972 串行消费 F3 GA 与 F2 四臂；F3 receipt 明示 owner26060 串行消费 F4 GA 与 F3 四臂。进程 argv 中的下一折名称不能替代 receipt 的消费范围。F4 GA 闭环不等于 F4 四臂完成。

## 逐臂经济结果

收益来自真实账户主窗 NAV，排除 anchor/buffer；超额为策略年化减同期沪深300声明窗年化。年化收益、最大回撤单位为 **%**，年化超额为 **pp**；回撤列为正幅度。展示保留6位小数，经济判断沿用原始值的 **年化 ≥ 0 且年化超额 > 0**，无容差升级。

| 折/臂 | 年化收益 % | 年化超额 pp | 最大回撤 % | 年化≥0 | 超额>0 | 经济联合 |
|---|---:|---:|---:|---|---|---|
| F1 A | +39.216248 | +22.309410 | 14.992923 | 是 | 是 | PASS |
| F1 B | +39.453648 | +22.546810 | 22.774389 | 是 | 是 | PASS |
| F1 C | +36.885952 | +19.979114 | 22.287539 | 是 | 是 | PASS |
| F1 D | +2.154650 | −14.752187 | 32.267423 | 是 | 否 | FAIL |
| F2 A | +69.746573 | +78.937190 | 9.042718 | 是 | 是 | PASS |
| F2 B | +1.556898 | +10.747514 | 11.751570 | 是 | 是 | PASS |
| F2 C | +80.710728 | +89.901345 | 10.468062 | 是 | 是 | PASS |
| F2 D | +24.702249 | +33.892866 | 8.801411 | 是 | 是 | PASS |
| F3 A | −27.573388 | −0.360702 | 26.410783 | 否 | 否 | FAIL |
| F3 B | −18.357224 | +8.855462 | 21.380447 | 否 | 是 | FAIL |
| F3 C | −8.437707 | +18.774979 | 24.558269 | 否 | 是 | FAIL |
| F3 D | −20.604251 | +6.608435 | 26.798647 | 否 | 是 | FAIL |
| F4 A（GA_ONLY） | +16.029696 | +36.555741 | 24.713656 | 是 | 是 | PASS |

F1 数据来源为既有 F1 报告“四臂全部结果”；F2/F3 为下列 `F2_ABCD_REPORT.md` / `F3_ABCD_REPORT.md` 的逐臂表；F4 A 为 `F4_GA_REPORT.md` 的独立重算表。F1 D 收益非负但跑输基准；F3 B/C/D 跑赢下跌市场仍亏损，均不通过两条件联合门。

## 永久证据与原 manifest 引用

证据总根为 `D:\code\cnn_evidence\`。下列目录均相对此根；文件名可直接定位，原 manifest SHA 是报告中的身份引用，本索引不重新哈希归档载荷。

| 范围 | 永久目录 | 小报告 / receipt / 清单 |
|---|---|---|
| F1 | `halfyear_four_arm_f1_band10_20261114` | [F1 文档](halfyear_four_arm_f1_band10_20261114.md)“存证”节；`SHA256SUMS.csv`、`provenance/source_map.json` |
| F2 audit | `halfyear_four_arm_f2_abcd_7da3880_audit_20261114` | `F2_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F2 consumer | `halfyear_four_arm_f2_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F3 audit | `halfyear_four_arm_f3_abcd_7da3880_audit_20261114` | `F3_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F3 consumer | `halfyear_four_arm_f3_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F4 GA | `halfyear_four_arm_f4_ga_7da3880_audit_20261114` | `F4_GA_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json`；`external_consumer/` 保存消费引用 |

| 原 producer manifest | SHA256 |
|---|---|
| F1 ABCD | `67835ead0f5118c0fd12c4476e2ff7b91f20a3f3244a206cb5ac5b41ed8b2657` |
| F2 GA / BCD | `b61fa071a0298cb5bdd90efad0536980581b5257b59ac6b00ae9a4acee3d7edf` / `aa953d59d1fbac0fae513722e9fda38c9fdd31d3c9632a1d4f2e0b61f91364b3` |
| F3 GA / BCD | `7859f1f759b345c3c00644067b159d27fe14cf80b439a04644dac8f35d33a7bb` / `bf107d06fd980b0703b4f7434a2e69e18d7176a8e875091901cf02a8ab109e1e` |
| F4 GA | `da90f3125c4b578a863e3a8ccadd8585b75cd069c58478a2cfeb8b3ad52d10f7` |

F2 consumer receipt 绑定 audit `MANIFEST.json` SHA256 `ae4ff9875fb74cbcac868a66b18561139e031af87ccc10fe887ffe7da50bc2d8`；F3 对应绑定 `63f656f3a1e67e6b39596e78713697bee4df32b8be990a4a15b4abe8eac5b1fb`。这些是审计归档清单，区别于上表 producer manifest。

## 证据局限与后续方向

F1 旧 c5 与 F2/F3 的 row-post、pre+post、daily 三 scope 观测并集峰值均10、超限均0，只证明已保存观测状态；F4 GA 的相同观察仅属 GA。G-C 零单场景未出现或缺场景覆盖，仍 **NOT_VERIFIED**，既不算场景通过，也不算经济失败。

core0.1.3 Parquet 只持久化15个经济字段；episode/order/fill/sequence 四 IDs 在 raw↔ledger 另行核对，Parquet 身份持久化仍 **NOT_PERSISTED**。正式税后资金预算、源数据 PIT、跨折 carry、稳定性和归零敏感性均未由此关闭。已消费历史窗口上的开发比较不构成干净样本外验证，不改既有 half_year 主档账面6/10、归零5/10结论。

[动态仓位管理与自适应执行](../agent/note/proposed/feature/2026-11-14-dynamic-position-management.md)仅为 **proposed 后续方向**，未实现或运行；当前固定政策与计划保持不变。
