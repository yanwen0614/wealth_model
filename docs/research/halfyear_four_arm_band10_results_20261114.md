# half_year band10 固定四臂：当前结果索引

状态观察窗口：**2026-11-15 00:14 +08:00**；下表金融结果沿2026-11-14 22:04冻结证据，未重跑或改判。十折四臂 producer 采集与逐折独立审计完成；F1 沿原 c5 runtime QG 验收范围闭环，F2–F10 各有完整消费闭项证据，F10补充receipt已绑定原consumer和audit。逐折冻结账面经济通过数为 **A/B 各6/10、C/D 各5/10**，均未达到8/10账面计数门。新29d reader限定type与30项tiny已通过，真实F1全根实读已通过；full40实际金融summary/proof仍运行、无终态，不宣告整体 study 验收完成或正式收益达标。本页不代表实时执行状态。

固定研究为十折 × 四臂 **40 格**，每臂分母恒为 **10**；本页逐折经济表已覆盖40格，缺失证据不填 0，不从各折选最佳政策。旧 `9ed3760` namespace 不计新增折。完整性通过、逐折经济计数与最终 reader 验收分别披露。

## 政策与身份

共同科学口径：`v2 / half_year / seed42 / band10 / exit600 / cash0 / cap10 / lot100 / core0.1.3 / raw / historical / CA-on / pretax`，**`formal_actual=false`**。A 为默认 target100/500；B 买3/卖1、C 买1/卖2、D 买3/卖2。B/C/D 的 `interval=exit_interval=3`，单位为**交易日**；已有跨日续建、现金预算、整手和成交反馈，不是日内分3批。比较对象为完整固定政策。

- F1 实际执行 `c5bb8e334d9ac0fbca1ff6bb1f9b1943c494c694`，详细结果及身份边界见 [F1 报告](halfyear_four_arm_f1_band10_20261114.md)。
- F2–F10 执行 H：`7da388071b8d58eeccf1ae281b4f2d7a1c103ea4`；九折四臂执行、独立审计与完整消费均有闭项证据。archive reader的`3f02`/`a6`/当前`29d17da`均是独立消费身份，不倒写 F1 c5、辅助6db 或 F2–F10 7da 执行身份。
- plan semantic SHA256：`e687befe7e8dc517343802dd9c50bec89e5a058d4978506e4e93f1793d00dd8b`；exact-file SHA256：`018f2a42da16b439ef7b5957785b1a9576cc5c04adf4b89278d53a28e929d0ad`。
- 各折 checkpoint/训练身份独立保留；不宣称40格同执行快照或十折训练同 HEAD。政策与引用规则见 [implemented 逐折决策](../agent/note/implemented/feature/2026-11-14-four-arm-folds.md)。

## 完成范围与真实退出记录

以下 PID/exit 均转录自指定报告及消费侧录；A_deg 是退化门辅助账户，不计为第五臂。F2–F10 的 A 来自同折 GA，BCD 来自各自四臂根。

| 覆盖 | producer 执行完成 | 独立 audit | 整包 consumer | 经济结果 A/B/C/D |
|---|---|---|---|---|
| F1 ABCD | child19752 / exit0 | child22628 / exit0，完整一致 | 原 c5 独立 runtime QG 完成，沿原验收范围闭环；不主张新7da整包 consumer 身份 | PASS / PASS / PASS / FAIL |
| F2 ABCD | GA29024、BCD26268，均 exit0 | child23436 / exit0，观测产物 PASS | owner26972 / exit0，新 receipt 闭项 | PASS / PASS / PASS / PASS |
| F3 ABCD | GA3336、BCD22268，均 exit0 | child25492 / exit0，观测产物 PASS | owner26060 / exit0，新 receipt 闭项 | FAIL / FAIL / FAIL / FAIL |
| F4 ABCD | GA12412、BCD5432，均 true exit0，producer PASS/COMPLETE | child26332 / exit0，四臂观测产物 PASS | owner28700 / exit0，新 receipt 闭项 | PASS / PASS / PASS / PASS |
| F5 ABCD | GA26140、BCD23408，均 true exit0 | child10724 / exit0，四臂观测产物 PASS | owner27436 / exit0，新 receipt 闭项 | PASS / PASS / PASS / PASS |
| F6 ABCD | GA17820、BCD21092，均 true exit0 | child23636 / exit0，四臂观测产物 PASS | owner27064 / exit0，新 receipt 闭项 | FAIL / FAIL / FAIL / FAIL |
| F7 ABCD | GA19620、BCD16648，均 true exit0 | child25820 / exit0，四臂观测产物 PASS | owner24376 / exit0，新 receipt 闭项 | FAIL / FAIL / FAIL / FAIL |
| F8 ABCD | GA12048、BCD27056，均 true exit0 | child28132 / exit0，四臂观测产物 PASS | owner28960 / exit0，新 receipt 闭项 | PASS / PASS / FAIL / PASS（冻结账面） |
| F9 ABCD | GA27404、BCD26664，均 true exit0 | child11420 / exit0，四臂观测产物 PASS | owner29324 / exit0，新 receipt 闭项 | PASS / PASS / PASS / PASS（冻结账面） |
| F10 ABCD | GA15320、BCD2260，均 true exit0；BCD于21:31:49 +08:00结束 | child26324 / exit0，四臂观测产物 PASS | final owner11988 / exit0、runtime7596，21:52:03 +08:00封存侧录 | FAIL / FAIL / FAIL / FAIL（冻结账面） |

F2–F9 原审计报告及 `ARCHIVE_RECEIPT.json` 的 consumer **PENDING** 是其封存时状态，保持原文；当前闭项由各自独立的 `full_consumer.../RECEIPT.json` 补足。F2 receipt 明示 owner26972 串行消费 F3 GA 与 F2 四臂；F3 receipt 明示 owner26060 串行消费 F4 GA 与 F3 四臂；F4 receipt 明示 owner28700 串行消费 F5 GA 与 F4 四臂；F5 receipt 明示 owner27436 串行消费 F6 GA 与 F5 四臂；F6 receipt 明示 owner27064 串行消费 F7 GA 与 F6 四臂；F7 receipt 明示 owner24376 串行消费 F8 GA 与 F7 四臂；F8 receipt 明示 owner28960 串行消费 F9 GA 与 F8 四臂；F9 receipt 明示 owner29324 串行消费 F10 GA 与 F9 四臂。进程 argv 中的下一折名称不能替代 receipt 的消费范围。

F10 的 `completion.json`、`consumer_owner.json` 与独立审计 `ARCHIVE_RECEIPT.json` 另行绑定 final consumer 原 owner11988/exit0、runtime7596及四臂完整 proof/generation/coverage。独立 raw auditor 内部 PENDING 占位保持不变，外部完成绑定是独立证据层；不将逐折消费等同于新 archive reader 的最终40格验收。

F10 新增 `halfyear_four_arm_f10_full_consumer_7da3880_20261114/RECEIPT.json` 绑定相同11988/exit0、四臂全部proof/generation/coverage=true与独立26324/exit0及audit manifest；原final consumer与audit seal不回写。此receipt明确 `study_complete_claimed=false`、`formal_actual=false`。

## 逐臂经济结果

收益来自真实账户主窗 NAV，排除 anchor/buffer；按各折实际主窗交易日数 n 使用年化指数 **242/(n−1)**，超额为策略年化减同期沪深300声明窗年化。年化收益、最大回撤单位为 **%**，年化超额为 **pp**；回撤列为正幅度。展示保留6位小数，经济判断沿用原始值的 **年化 ≥ 0 且年化超额 > 0**，无容差升级。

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
| F4 A | +16.029696 | +36.555741 | 24.713656 | 是 | 是 | PASS |
| F4 B | +62.069659 | +82.595703 | 21.330888 | 是 | 是 | PASS |
| F4 C | +37.162398 | +57.688443 | 20.250056 | 是 | 是 | PASS |
| F4 D | +92.346180 | +112.872224 | 19.698462 | 是 | 是 | PASS |
| F5 A | +101.115274 | +82.078702 | 7.791677 | 是 | 是 | PASS |
| F5 B | +40.967745 | +21.931173 | 8.692238 | 是 | 是 | PASS |
| F5 C | +87.741864 | +68.705292 | 6.998673 | 是 | 是 | PASS |
| F5 D | +49.473776 | +30.437204 | 5.318396 | 是 | 是 | PASS |
| F6 A | −24.208436 | −5.698861 | 15.811389 | 否 | 否 | FAIL |
| F6 B | −29.027649 | −10.518075 | 20.832132 | 否 | 否 | FAIL |
| F6 C | −3.825234 | +14.684340 | 8.383256 | 否 | 是 | FAIL |
| F6 D | −9.649765 | +8.859809 | 10.184387 | 否 | 是 | FAIL |
| F7 A | −45.578333 | −37.489306 | 45.159334 | 否 | 否 | FAIL |
| F7 B | −41.354666 | −33.265639 | 42.448303 | 否 | 否 | FAIL |
| F7 C | −54.749973 | −46.660946 | 48.059287 | 否 | 否 | FAIL |
| F7 D | −47.912369 | −39.823342 | 45.753887 | 否 | 否 | FAIL |
| F8 A | +36.503444 | +11.867311 | 15.127854 | 是 | 是 | PASS |
| F8 B | +35.728951 | +11.092818 | 14.355142 | 是 | 是 | PASS |
| F8 C | +20.256977 | −4.379155 | 19.091263 | 是 | 否 | FAIL |
| F8 D | +26.460279 | +1.824146 | 18.351888 | 是 | 是 | PASS |
| F9 A | +20.580300 | +37.674861 | 13.134628 | 是 | 是 | PASS |
| F9 B | +8.886368 | +25.980929 | 14.539103 | 是 | 是 | PASS |
| F9 C | +30.321907 | +47.416468 | 7.051425 | 是 | 是 | PASS |
| F9 D | +12.618130 | +29.712691 | 7.905309 | 是 | 是 | PASS |
| F10 A | +35.249705 | −5.634645 | 12.480654 | 是 | 否 | FAIL |
| F10 B | +28.078193 | −12.806156 | 10.750289 | 是 | 否 | FAIL |
| F10 C | +7.768695 | −33.115655 | 13.869282 | 是 | 否 | FAIL |
| F10 D | +8.607071 | −32.277279 | 13.152517 | 是 | 否 | FAIL |

F1 数据来源为既有 F1 报告“四臂全部结果”；F2–F10 来自下列各折 `F*_ABCD_REPORT.md` 的独立逐臂表。F1 D、F8 C 与 F10 四臂收益非负但跑输基准；F3 B/C/D 与 F6 C/D 跑赢下跌市场仍亏损，均不通过两条件联合门。F10 主窗126个交易日，指数为242/125，同期基准年化40.8843498849%。独立经济结果与 producer 完成、full consumer 闭项分别有证据，不扩展为正式税后通过；冻结 raw 账面 PASS 不证明正式可实现收益。

**F8 为冻结 raw 账面估值**，包含可能保留的陈旧末价；A/B/D 的账面 PASS 不等于正式可实现收益。各臂退市归零敏感性仍 **NOT_VERIFIED**，不借用旧 A 的结果替代本 H 或其他臂；估值、股票池及策略未改变。

**本轮完整逐折账面经济计数**（固定分母10；F1沿原c5验收、F2–F10为7da）：

| 固定政策 | 经济 PASS 折 | FAIL 折 | 通过数 |
|---|---|---|---|
| A target | F1/F2/F4/F5/F8/F9 | F3/F6/F7/F10 | 6/10 |
| B 3/1 | F1/F2/F4/F5/F8/F9 | F3/F6/F7/F10 | 6/10 |
| C 1/2 | F1/F2/F4/F5/F9 | F3/F6/F7/F8/F10 | 5/10 |
| D 3/2 | F2/F4/F5/F8/F9 | F1/F3/F6/F7/F10 | 5/10 |

四个已定义固定政策均未达到 **8/10 账面计数门**。这是本轮逐折冻结账面结果，不是新 archive reader 最终整链验收，也不证明所有分批或动态仓位方向无效；不据此改变臂、阈值或跨折择优拼接，不将40格逐折结果表齐全等同于真实 archive summary/proof 验收完成。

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
| F4 audit | `halfyear_four_arm_f4_abcd_7da3880_audit_20261114` | `F4_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F4 consumer | `halfyear_four_arm_f4_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F5 audit | `halfyear_four_arm_f5_abcd_7da3880_audit_20261114` | `F5_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F5 consumer | `halfyear_four_arm_f5_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F6 audit | `halfyear_four_arm_f6_abcd_7da3880_audit_20261114` | `F6_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F6 consumer | `halfyear_four_arm_f6_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F7 audit | `halfyear_four_arm_f7_abcd_7da3880_audit_20261114` | `F7_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F7 consumer | `halfyear_four_arm_f7_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F8 audit | `halfyear_four_arm_f8_abcd_7da3880_audit_20261114` | `F8_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F8 consumer | `halfyear_four_arm_f8_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F9 audit | `halfyear_four_arm_f9_abcd_7da3880_audit_20261114` | `F9_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json` |
| F9 consumer | `halfyear_four_arm_f9_full_consumer_7da3880_20261114` | `RECEIPT.json`，状态 `FULL_CONSUMER_REAL_OWNER_EXIT0` |
| F10 audit | `halfyear_four_arm_f10_abcd_7da3880_audit_20261114` | `F10_ABCD_REPORT.md`、`ARCHIVE_RECEIPT.json`、`MANIFEST.json`；外部 final consumer 完成已绑定 |
| F10 final consumer | `halfyear_four_arm_f10_final_consumer_7da3880_20261114` | `completion.json`、`consumer_owner.json`、`F10_original_owner.json`、`F10_four_consumed.json`、`MANIFEST.json` |
| F10 consumer补充绑定 | `halfyear_four_arm_f10_full_consumer_7da3880_20261114` | `RECEIPT.json`、`MANIFEST.json`；不修改上述两根原seal |
| F4 BCD stagecopy | `halfyear_four_arm_f4_bcd_7da3880_20261114` | `PRESERVATION.json`，记录 `COPIED_HASH_VERIFIED`；仅为保全索引，不替代独立 audit 或 full consumer |

F10 final consumer 永久根的 `completion.json` 记录原 producer2260/exit0、manifest 及 `F10_FINAL_DRAIN_REAL_OWNER_EXIT0`；`consumer_owner.json` 记录11988/exit0，`F10_four_consumed.json` 记录 F10/H/plan 与 `complete_consumer_proof_verified=true`。其 consumer 清单与独立 audit 清单分别保留，不能混称同一 manifest。F4 stagecopy 仅为保全索引，不替代独立核验。

| 原 producer manifest | SHA256 |
|---|---|
| F1 ABCD | `67835ead0f5118c0fd12c4476e2ff7b91f20a3f3244a206cb5ac5b41ed8b2657` |
| F2 GA / BCD | `b61fa071a0298cb5bdd90efad0536980581b5257b59ac6b00ae9a4acee3d7edf` / `aa953d59d1fbac0fae513722e9fda38c9fdd31d3c9632a1d4f2e0b61f91364b3` |
| F3 GA / BCD | `7859f1f759b345c3c00644067b159d27fe14cf80b439a04644dac8f35d33a7bb` / `bf107d06fd980b0703b4f7434a2e69e18d7176a8e875091901cf02a8ab109e1e` |
| F4 GA | `da90f3125c4b578a863e3a8ccadd8585b75cd069c58478a2cfeb8b3ad52d10f7` |
| F4 BCD（producer / stagecopy 引用） | `50dceeb87f46b189e0480d9459afe42a71acf4b45be356ff33beeeb151c9bc5e` |
| F5 GA / BCD | `fc9b215c585e860a2fb20d30ebc2f41d4020eca35f81f9eb92a280e27a87390b` / `3e118553b68a49cf3057b3f9cd51cae8a549df9b2411ff0913325b1fa100a864` |
| F6 GA / BCD | `cfd9024467019d44906a084462bbd157fd4443d9dd057c9a87c8de726277ed59` / `153aea472209024c0727d54d43ce2182ce2ec60f64dc9330658dcc684072073a` |
| F7 GA / BCD | `208ebcd644674f5ea1fe06861b8d7834f42041954b329d5411878d7ea7cc22a9` / `1ff858d46a115365dd91d9a5fe4e1c70311f552be6a9ba61e38344b2062e0acd` |
| F8 GA / BCD | `bec32f71ab7da4c0e9a75559509e65c04bc13e4d70cd5a22ca9f140b055906a8` / `a42e2882465ad4718a28525491771df97b082fff321f0338f53c09d54b926bde` |
| F9 GA / BCD | `5fe76cf9df672a9f7b426fb1758161a85ba548b90a1bb67b6aadf7170294aeeb` / `38ab4b727c122861d1a509e77f4a3efa8ed0ed0e085ef0d6f8ec9980b0b9e2c4` |
| F10 GA / BCD | `6dd0af04d845d4d8738e5ed2bdae3bbe059d4ba6c108213d731385f8d24c456f` / `80f5ad4bcb486672fb8db0964b951bca45a06942ba249adc8e3c796057e029c6` |

F2 consumer receipt 绑定 audit `MANIFEST.json` SHA256 `ae4ff9875fb74cbcac868a66b18561139e031af87ccc10fe887ffe7da50bc2d8`；F3 对应绑定 `63f656f3a1e67e6b39596e78713697bee4df32b8be990a4a15b4abe8eac5b1fb`。这些是审计归档清单，区别于上表 producer manifest。

F4 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `042530d1eb23c91273c36c3cce7e8c68e9d78fb92600d611f3de87443fae37c3`，并保留原 PENDING 报告不变的声明。

F5 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `91f476a5cf6aac95ee4149aee08b684d347342da10e7cccf4d305b10535a7b1c`，并保留原 PENDING 报告不变的声明。

F6 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `3d6cb8ad0466d3a4fecb97d4e46e321185c522bfabb7bc35e24a3552a2167344`，并保留原 PENDING 报告不变的声明。

F7 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `ea341a4fa1df0022db902f28c13098ff2926b288a8dcb0bfe2d93ab2bfddb17c`，并保留原 PENDING 报告不变的声明。

F8 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `1a3865b4f4550a2ddc0b7418ae943bec29c2c885f9606dc6473e1104d5e198d4`，并保留原 PENDING 报告不变的声明。

F9 consumer receipt 对应绑定 audit `MANIFEST.json` SHA256 `27b4a4999484d549aecb863ad6bd20ecb609c8aa178445210f9ac20a2059ac8f`，并保留原 PENDING 报告不变的声明。

F10 audit `MANIFEST.json` SHA256 为 `132b341a9c22ac3ae96254bc62331851d4a05710fd377620ebf1f33ea9967fe8`；其 `ARCHIVE_RECEIPT.json` 以 `COMPLETED_EXTERNAL_CONSUMER_EVIDENCE_BOUND` 绑定 final consumer 侧录与真实退出，区别于 auditor 内部保留的 PENDING 占位。

F10补充 `RECEIPT.json` SHA256：`bf8c622dee9369d0f1c87a94027ff947505fc3f4634e1a28e662828019f70d2b`；其 `MANIFEST.json` SHA256：`b79743fb9f98386aa776c61a6b29eb33d0b854cae1791c98cf84ff6db0c5305b`。三种清单身份（原consumer、audit、新补充）分别保留。

## 证据局限与后续方向

F1 旧 c5 与 F2–F10 的 row-post、pre+post、daily 三 scope 观测并集峰值均10、超限均0，只证明已保存观测状态。G-C 市场场景覆盖仍 **NOT_VERIFIED**，既不算场景通过，也不算经济失败。

[F9 独立报告](D:/code/cnn_evidence/halfyear_four_arm_f9_abcd_7da3880_audit_20261114/F9_ABCD_REPORT.md)记录 C/D 各1个 `complete:target_met`：2024-11-11、`600807.SH#0`、`exit_leg=0`，trace 行分别397/433。严格 prior same-day、same episode/leg/order 的先前卖出 fill 关联为空；T+1/停牌/涨跌停/部分成交四场景各为 `observed_true=0 / unknown=1 / NOT_VERIFIED`，原值为 null，未补 false。**complete 不等于 filled**，不证明 T+1 原因或真实市场场景覆盖。

[F10 独立报告](D:/code/cnn_evidence/halfyear_four_arm_f10_abcd_7da3880_audit_20261114/F10_ABCD_REPORT.md)中 C/D 的 G-C 观察均为空，四市场场景各 `observed_true=0 / unknown=0 / NOT_VERIFIED`；不继承 F9 的事件或 unknown1。F10 A/B/C/D 的 raw=store rows 分别142/188/160/197，实际 fills 分别136/170/157/185，orders 分别142/188/160/197，行数不等于实际成交数。

archive reader的质量验收与金融消费分列。原`3f02`限定类型检查失败及`a6`真实F1 child12040/exit1证据保留，不改变producer金融结果或重开F1原c5验收。当前consumer `29d17daf7e5355b7d0619f5d4b18c152ef4368c2` 的限定type、30项tiny及真实F1全根实读已通过；full40实际金融summary/proof尚未验收，单折通过不扩大为全40格通过。

[限定质量comparison.json](D:/code/cnn_evidence/halfyear_four_arm_consumer_identity_fix_20261114_d9cc1c8689d2/quality/comparison.json)记录a6基线与未提交修复的type均为0 errors、exit0；基线目标为`four_arm_archive.py`、`four_arm_archive_paths.py`、`four_arm_proof.py`、`four_arm_reports.py`及`test_four_arm_archive.py`，修复范围另含`test_four_arm_consumer_identity.py`。[freeze.json](D:/code/cnn_evidence/halfyear_four_arm_consumer_identity_fix_20261114_d9cc1c8689d2/freeze.json)将该修复与29d consumer绑定，记录30 tests、0 failure/error/skip、torch未导入；独立QG为CODE/TINY PASS。该type通过只限所列目标，不是全仓通过，也不为full40新增type门。

永久证据根 `D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/`：[owner.json](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/owner.json)记录Popen child2272真实exit0、23:33:39～23:41:16.538 +08:00及HEAD不变/clean；[result.json](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/result.json)为`FRESH_ARCHIVE_F1_FOUR_ARM_PROOF_VERIFIED`，`all_required_cells_financially_recomputed=true`、`proof_cells_verified=4`、`producer_archive_count=1`、`same_execution_commit_claimed=false`。summary SHA256为`c4ba02f95201d24255fad4a86c58e3aee94ba9137dc5029722ff9652b52af0fa`，F1四格A/B/C经济PASS、D FAIL；producer c5与consumer29d仍分明。

full40已于2026-11-14 23:41:16.930 +08:00串行启动（Popen22472、actual24036），截至本窗口仍运行、无完成或退出结论；待验的是40格实际金融summary/proof，状态仍 **UNVERIFIED**，不提前标COMPLETE。已通过的限定type不列为待办。执行 H/plan 保持不变。

本版本包含因果probe与税务foundation，尚无二者组合运行验证。因果运行证据绑定`9e52acb`，[探针说明](causal_boundary_probe.md)仅覆盖合成F80边界/故障灵敏度，历史十折IO、完整源PIT、真实source/context闭环及逐位重训未关闭；税务运行证据绑定`52636b1`，[有限验收范围](../../backtest/cnn_adapter/tax_ledger/README.md)不含父包门面、生产runner/core cash/debit与完整税务规则。组件单独通过不能代替组合验收或正式税后能力。

core0.1.3 Parquet 只持久化15个经济字段；episode/order/fill/sequence 四 IDs 在 raw↔ledger 另行核对，Parquet 身份持久化仍 **NOT_PERSISTED**。正式税后资金预算、源数据 PIT、跨折 carry、稳定性和归零敏感性均未由此关闭；F8 冻结账面已独立重算，但退市归零敏感性仍未核验。已消费历史窗口上的开发比较不构成干净样本外验证，不改既有 half_year 主档账面6/10、归零5/10结论。

[动态仓位管理与自适应执行](../agent/note/proposed/feature/2026-11-14-dynamic-position-management.md)仍为 **proposed 后续方向**；设计审查已通过、编码获授权，尚无实测结果，本版本未接入该政策。当前固定政策与计划保持不变。
