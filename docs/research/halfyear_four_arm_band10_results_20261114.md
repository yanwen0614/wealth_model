# half_year band10 固定四臂：当前结果索引

状态观察窗口：**2026-11-15 03:18 +08:00**。十折四臂producer采集、逐折独立审计及原范围完整消费均闭项；29d reader的真实F1与full40归档金融proof完成，独立金融产物审查PASS。下表40行金融结果保持原值，账面经济通过 **A/B各6/10、C/D各5/10**，均未达到8/10账面计数门。390候选另获正常父包导入及70项定向组合回归PASS；该验证不表示在390重跑金融账户，也不构成正式税后收益达标或完整研究目标验收。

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

四个已定义固定政策均未达到 **8/10 账面计数门**。逐折计数与已完成的archive金融proof一致；金融产物验收PASS不构成策略经济验收PASS，也不证明所有分批或动态仓位方向无效。不改变臂、阈值或跨折择优拼接；真实税后、稳定性、PIT、归零敏感性和跨折carry仍按下文边界披露。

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

archive reader的质量验收、实际金融消费与独立产物审查分列。原`3f02`限定类型检查失败及`a6`真实F1 child12040/exit1证据保留，不改变producer金融结果或重开F1原c5验收。consumer `29d17daf7e5355b7d0619f5d4b18c152ef4368c2` 的限定type、30项tiny及真实F1/full40金融proof均已完成；独立QG结论为 **FINANCIAL_ARTIFACT_REVIEW PASS**，经济目标未通过。

[限定质量comparison.json](D:/code/cnn_evidence/halfyear_four_arm_consumer_identity_fix_20261114_d9cc1c8689d2/quality/comparison.json)记录a6基线与未提交修复的type均为0 errors、exit0；基线目标为`four_arm_archive.py`、`four_arm_archive_paths.py`、`four_arm_proof.py`、`four_arm_reports.py`及`test_four_arm_archive.py`，修复范围另含`test_four_arm_consumer_identity.py`。[freeze.json](D:/code/cnn_evidence/halfyear_four_arm_consumer_identity_fix_20261114_d9cc1c8689d2/freeze.json)将该修复与29d consumer绑定，记录30 tests、0 failure/error/skip、torch未导入；独立QG为CODE/TINY PASS。该type通过只限所列目标，不是全仓通过，也不为full40新增type门。

永久证据根 `D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/`：[owner.json](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/owner.json)记录Popen child2272真实exit0、23:33:39～23:41:16.538 +08:00及HEAD不变/clean；[result.json](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/f1_financial/result.json)为`FRESH_ARCHIVE_F1_FOUR_ARM_PROOF_VERIFIED`，`all_required_cells_financially_recomputed=true`、`proof_cells_verified=4`、`producer_archive_count=1`、`same_execution_commit_claimed=false`。summary SHA256为`c4ba02f95201d24255fad4a86c58e3aee94ba9137dc5029722ff9652b52af0fa`，F1四格A/B/C经济PASS、D FAIL；producer c5与consumer29d仍分明。

full40由owner27456持有Popen child22472（actual24036），2026-11-14 23:41:16.930～2026-11-15 02:38:23.232 +08:00，`Popen.wait`真实exit0、29d HEAD不变且clean。永久根同上，见[full40 owner](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/full40_financial/owner.json)、[result](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/full40_financial/result.json)、[COMPLETE](D:/code/cnn_evidence/halfyear_four_arm_archive_acceptance_29d17da_20261114_0c30faac6879/COMPLETE.json)。结果为`FRESH_ARCHIVE_FULL40_PROOF_VERIFIED`，40/40格、19个producer archives、`all_required_cells_financially_recomputed=true`、`same_execution_commit_claimed=false`；summary SHA256为`695feeb205b0af76dd74f01f81da02aee1befc68ad01062ac9e2345451ac75e0`。金融运行H仍为29d，不改写为390。

独立[金融产物verdict](D:/code/cnn_full_20260905/cnn/tmp/archival_financial_qg_29d_20261115/qg_verdict.json)记录3116项核对、无矛盾、审查child24796/exit0；QG会话`ses_e2a0dccfcffeha7EaC4n16qqwv`正式消息`msg_1db73b3b2001eEegYwust38bJ7`确认PASS。审查范围是完成产物、来源绑定与原逐折独审关联，**未独立重跑或重算40账户**。原HANDOFF的“独审待交”是封存时状态，不回写，由该verdict及消息给出当前结论。

候选`390c23487e2f7d20fc230ab49f694a7b9f419e29`的70项定向组合回归（因果9＋税务31＋archive30）为0F/0E/0S，正常父包`backtest`、`backtest.cnn_adapter`、`backtest.cnn_adapter.tax_ledger`均实载本树，`torch_loaded=true`，20项加载源码身份匹配且运行前后稳定；内层25992持child24372、外层28116持wrapper22972均真实exit0。原9d的40项证据独立保存，不由70项结果覆盖原运行身份。

永久[390补充manifest](D:/code/cnn_evidence/integration_components_9d386c2_20261115/supplements/integration_390c234_70/MANIFEST.json) SHA256为`9f09183be02785474dced29b5dc00a4554e8f3c1afabaf9a3571b73c61d82971`（60 payload、411804 B），绑定原9d manifest `9edbb1b1cc9ae4a004e2fce189759bf0d0b6d2b295410c067efbc517293c0de9`。封存状态`COPY_VERIFIED_QG_PENDING`保留；独立QG会话`ses_e25845745ffeLGr4tFaYA1B5N2`消息`msg_1db7854e0001xol0EU0IfZk94Z`已给 **INTEGRATION_70_UNIT PASS**，补充receipt绑定可另存，不回写原seal。该结论限正常导入和所列定向组合回归，不涵盖全仓、金融重算或生产现金接线。

因果实测仍绑定`9e52acb`，[探针说明](causal_boundary_probe.md)仅覆盖合成F80边界/故障灵敏度，历史十折IO、完整源PIT、真实source/context闭环及逐位重训未关闭。税务原独立实测仍绑定`52636b1`；390已通过正常父包导入，但[税务范围](../../backtest/cnn_adapter/tax_ledger/README.md)仍不含生产runner/core cash/debit接入与完整税务规则，`formal_actual=false`。各运行证据H与文档版本分别记录。

core0.1.3 Parquet只持久化15个经济字段；episode/order/fill/sequence四IDs在raw↔ledger另核，Parquet身份持久化仍 **NOT_PERSISTED**。40格归零敏感性均 **NOT_COMPUTED**，`parameter_stability_verified=false`、`cross_fold_carry_verified=false`、`formal_actual=false`；PIT和外部依赖完整复现未获证明。G-C为18格`OBSERVED_ONLY`、22格无观测声明，不代表所有市场条件覆盖。F8冻结账面已独立重算但归零敏感性未验，不借旧A敏感性替代新臂；不改变既有half_year原主档账面6/10、归零5/10的另一实验结论。固定四政策方向已停止推进，上述未覆盖项是结果限制，不是当前执行清单或追加运行授权。

当前源码提供[动态仓位政策](../agent/note/implemented/feature/2026-11-14-dynamic-position-management.md)的显式研究开关，默认关闭，入口契约见[动态研究接口](dynamic_position_study.md)。历史30f来源、审批、plan及[输入技术验收](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/RUN_RESULT.json)身份不变；首轮K3:F1/F2/F3执行/独立消费及金融ARTIFACT审查均完成，经济1 PASS、2 FAIL。已在F3暂停，全部新账户停止，后27节点未授权。已合main的d90获[有限工程验收](../agent/note/implemented/bug-fix/2026-11-15-dynamic-type-boundaries.md#consequences)，本次实际115项与同源码静态/组件信用分列；不构成新账户授权，不把旧30f审批换绑新H，固定四政策、原40格、封存plan与receipt不改。

### 动态K3前缀的当前结果

截至2026-11-15，K3:F1/F2/F3均已独立消费、producer/consumer/outer真实exit0，金融ARTIFACT审查均PASS；经济判定为主窗研究年化≥0且年化超额>0，研究年化按242/(Nmain−1)，buffer另列。下表总收益、HS300累计收益和年化单位为%，年化超额为pp，保留9位小数。三scope峰值/超限仅指已保存的观测状态，不扩展为含pending的完整峰值。

| 动态节点 | 主窗总收益 % | HS300累计 % | 研究年化 % | 年化超额 pp | 三scope峰值/超限 | 经济 | 金融QG |
|---|---:|---:|---:|---:|---|---|---|
| K3:F1 | +24.980996802 | +7.844657623 | +58.602408860 | +41.695570971 | 均10 / 均0 | PASS | PASS |
| K3:F2 | −5.139751370 | −4.781938433 | −9.860790606 | −0.670173835 | 均10 / 均0 | FAIL | PASS |
| K3:F3 | −10.896396962 | −14.347922508 | −21.069867268 | +6.142818320 | 均10 / 均0 | FAIL | PASS |

相同三窗的旧A为F1/F2经济PASS、F3 FAIL（2/3），动态为F1 PASS、F2/F3 FAIL（1/3）。F1/F3总收益有改善，但没有新增经济PASS窗，F2由PASS退为FAIL。这仅描述三开发窗，不外推十折、不合成三窗连续NAV，也不据1/3否定所有动态方向；现有证据不足以支持改参或扩大账户范围，保持暂停评估。

来源为永久前缀根 `D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/` 下的 [F1报告](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F1/a0001/consumer_report.json)及[F2报告](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F2/a0001/consumer_report.json)，两者producer/consumer H均为30f、旧A对照MATCHED。[F1 receipt](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F1/a0001/consumer_report.receipt.json) SHA256为`f70821d0f725d6153e33b0809a98c452c86fd42b4bad82ea1aacfa6798285cae`；[F2 receipt](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F2/a0001/consumer_report.receipt.json)为`029e8210cebf806c24cbc8e97e03c7fd835ca77dfa17f0b7122663ad63b62c92`。F1 QG金融审查消息为`msg_1dd5453d8001R7Xw5tnckPpKtJ`；技术ARTIFACT PASS不替代经济判定，F2实际亏损且跑输基准仍记FAIL。

F3主窗实际为 **2021-10-08～2022-03-31，119日/118期**，研究年化使用242/118；HS300主窗年化−27.212685588%，最大回撤13.897226165%。core年化−20.912774748%使用242/119，是另一口径，不替换研究年化−21.069867268%；正超额不抵消实际负收益，仍记经济FAIL。相对旧A同窗总收益−14.555151%、研究年化−27.573388%，分别改善3.658754pp及6.503520pp，未改变FAIL；`MATCHED`仅支持共享context下的观察政策比较，不是单规则因果归因。

F3主窗末现金538771.03038元＋6只已上市持仓账面市值352265元＝NAV891036.03038元；末日marks同日，缺失/陈旧mark和应收为0。buffer于2022-04-07全清，NAV886856.84696元、相对主窗末−0.469025188%，单独报告，不替主窗经济判定；raw fill身份join228笔、snapshot/ledger bridge123日。

F3永久根为`D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/`：[EXECUTION_TERMINAL](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/execution/K3_F3_a0005/EXECUTION_TERMINAL.json) SHA256为`94024c2309a619027e7084f06979675d23a921cb27df31c3503cd57cff9b2d91`，绑定[consumer报告](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/cells/K3_F3/a0005/consumer_report.json) SHA256 `d6075cdd6c6da6b897b8867a566065e833b681b10ba926e1e8a3c7da99d7c8e1`及[receipt](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/cells/K3_F3/a0005/consumer_report.receipt.json) SHA256 `cfc3d8c13dfb96d91c44c2384ad685f2e76e5e019970b0bb1d6efbc205492577`。F3独立QG为FINANCIAL_ARTIFACT_REVIEW PASS（`ses_e258341eeffenqAYQsO6Piidty`、`msg_1ddcfb326001ivBM353MiVl46I`），核对实际小文件SHA并作小NAV/benchmark独立算术；未重跑账户或完整ledger，不升级为PIT或税后认证。

首轮三格为1 PASS、2 FAIL，全部新账户已停止，后27节点未授权。旧启动技术失败保留，不计经济分母，不把重试记为新折；三格不构成十折/30格、稳定性、干净OOS或正式税后通过。`final_source_content_proof=false`、`formal_actual=false`、源PIT和科学oracle独立性边界保留。F3费用与记录事件由下方三日志诊断补列；原终态cost aggregate=null保持封存字节，不回写。含pending完整事件峰和未提交cash/slot拒因仍不可独立确认，保留null，不填0。资源决策及实测范围见[F3-only预算note](../agent/note/implemented/process/2026-11-15-f3-account-resource-budget.md)。

#### 三格费用与记录视图

以下均为已封存实际输出的小诊断，不重算账户。现金费用为commission＋stamp tax＋transfer fee，slippage已嵌入执行价，仅单列、不再扣除。主窗和buffer按成交日期分开；fills是实际成交事件数，不是raw/store行数。

| 节点 | 主窗fills | 主窗现金费用 元 | 主窗内含slippage 元 | buffer fills | buffer现金费用 元 | buffer内含slippage 元 |
|---|---:|---:|---:|---:|---:|---:|
| K3:F1 | 219 | 8453.28398 | 27111.00000 | 4 | 377.71444 | 636.00000 |
| K3:F2 | 243 | 8537.51370 | 20554.50000 | 8 | 532.81060 | 868.00000 |
| K3:F3 | 222 | 7619.96962 | 15355.00000 | 6 | 425.18342 | 814.00000 |

F3主窗费用拆分为2179.83440＋5222.17600＋217.95922＝7619.96962元。F3声明test起日2021-10-01，实际主窗首交易日2021-10-08、anchor为2021-09-30；不得套用其他年份窗口。

利用度来自非终端主窗decision记录，按已观察日等权。listed mark视图不含未上市权益和应收，不是总资产权重，不把现金与listed视图强制归一成100%。

| 节点 | 记录数 | 可用现金均值 %NAV | listed视图均值 %NAV | 实际上市持仓数均值 |
|---|---:|---:|---:|---:|
| K3:F1 | 117 | 58.6750680 | 41.3247813 | 7.3761 |
| K3:F2 | 123 | 47.0844673 | 52.8815564 | 8.6423 |
| K3:F3 | 118 | 64.8607793 | 35.1392207 | 6.0339 |

F3记录的decision occupied slots含pending预约，均值6.9237、最大10；只覆盖上述118条decision，不代表含pending的全部事件峰，也不能据此补推未发单cash/slot拒因。

F1/F2来源为各自[F1 DIAGNOSTIC](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/execution/K3_F1_a0001/DIAGNOSTIC.json)、[F2 DIAGNOSTIC](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/execution/K3_F2_a0001/DIAGNOSTIC.json)及[F1 UTILIZATION](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/execution/K3_F1_a0001/UTILIZATION.json)、[F2 UTILIZATION](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/execution/K3_F2_a0001/UTILIZATION.json)。F3来源为独立[REPORT.json](D:/code/cnn_evidence/dynamic_F3_diagnostic_20261115_0001/REPORT.json)（SHA256 `ff67037ff1a3835bbd24d4fb94db3110fedcb42ff604d343619069e53950cc3d`）、[SUMMARY](D:/code/cnn_evidence/dynamic_F3_diagnostic_20261115_0001/SUMMARY.md)及[COSTS](D:/code/cnn_evidence/dynamic_F3_diagnostic_20261115_0001/COSTS.csv)。该F3诊断只读封存三类小日志及绑定元数据，未读ledger、states/provider/parquet或远端，未新跑账户；不升级为全流水或单规则因果认证。

#### F3触发、订单完成与目标达成分列

| 记录原因 | 目标触发（不同cycle/version） | intents | fill events | 完整OrderResult完成 |
|---|---:|---:|---:|---:|
| PROBE / first_entry | 105 | 105 | 105 | 105 |
| confirmation_upgrade | 18 | 18 | 18 | 18 |
| double_weak | 78 | 78 | 78 | 78 |
| rank_exit | 21 | 21 | 21 | 21 |
| 半退 / profit_first_weak（本批未观察） | 0 | 0 | 0 | 0 |
| TERMINAL_PHASE | 不计目标触发 | 6 | 6 | 6 |

实际228个订单均filled，完整OrderResult完成要求状态filled且请求股数全部成交；`cycle_closed`有105个不同周期。上述两者均不证明fill瞬间账户目标股数已达成：`target_shares_reached_on_fill_distinct_cycle_version=null`，本诊断未独立读ledger，不用订单完成或周期关闭代替目标达成。0仅表示本批相应事件未观察；未记录/不可观测条件仍为unknown，不补0。

#### F2证券贡献：实际账面路径

区间为2021-04-01～2021-09-30，空仓anchor为2021-03-31，初始资金100万元。证券贡献定义为卖出金额−买入金额−现金费用＋实际末日账面资产；滑点已含成交价，不二次扣除。实际CA现金保留全局未分摊桶，不猜按码归属。以下差额均为 **dynamic−A，单位元**，不含单证券CA分配。

| 实际路径分组 | 证券数 | 贡献差额 元 |
|---|---:|---:|
| 仅A实际成交/持有（A-only） | 16 | −239467.463920 |
| 仅动态实际成交/持有（dynamic-only） | 62 | +8477.715260 |
| 两臂均实际成交/持有（common） | 36 | −123616.989726 |
| 实际未分摊净CA现金差 | 不按码分配 | −5369.000000 |

114码证券贡献差（不含CA）为−354606.738386元，加实际未分摊净CA差−5369元，得到实际NAV变化差 **−359975.738386元**。两臂现金及NAV在0.000001元容差内对账通过，单臂各项残差绝对值均小于4.3e−10元；跨臂差额的未解释NAV残差仍为 **−4.802132025361061e−10元**，不覆写为0，其他未分摊桶见原报告。

002176.SZ的A贡献为149593.826200元，动态无实际成交或持有；300409.SZ、600089.SH的A贡献分别为57660.722080元、49676.947000元。common中的600704.SH、300708.SZ、601377.SH，其dynamic−A差额分别为−44684.895640元、−26494.408960元、−24437.978780元。

300708.SZ两臂成交日期相同，但数量与执行价格均不同，不能描述为“只有仓位数量差”。`CA_cash_by_code=null`表示未提供按码CA付款归属，`reason=null`或CSV空值不补推拒单原因。未参与臂的贡献0只表示本窗无观察成交/持仓；本批unknown-end-mark及missing_terminal_marks清单均为空。

永久[REPORT.json](D:/code/cnn_evidence/dynamic_F2_contributions_20261115_0001/REPORT.json) SHA256为`77594695b5b2b68ca97748b8a94e620060011711931d88c60c2075e457bb4d7c`；另见[SUMMARY](D:/code/cnn_evidence/dynamic_F2_contributions_20261115_0001/SUMMARY.md)、[PER_CODE](D:/code/cnn_evidence/dynamic_F2_contributions_20261115_0001/PER_CODE.csv)及[实际成交示例](D:/code/cnn_evidence/dynamic_F2_contributions_20261115_0001/EXAMPLE_TRADES.csv)。该分解只描述实际成交/持有路径，不是单规则因果归因；未提交拒因不推断，不构造最优持有或替换路径收益。范围仍为pretax开发诊断、`formal_actual=false`，不改变原固定40格或动态F2经济FAIL。

有限QG复核为 **FINANCIAL_ARTIFACT_REVIEW PASS**（`ses_e258341eeffenqAYQsO6Piidty`、`msg_1ddc468c0001zWhxBu8sxaDD26`），仅支持四份指定产物的内部一致性。该复核未启动subprocess、未重新hash REPORT、未读取原始ledger或重算账户，不追加独立SHA验证或完整原始流水认证，也不升级PIT、正式税后或单规则因果结论。

**F2旧A的有效入选范围**：旧H7da的实际源码绑定为factory=None→target、额外过滤全关。令L为完整排名、O为占用集合，`selected=[c for c in L[:100] if c not in O][:max(10-len(O),0)]`；占用最多10时，把扫描切片换成`L[:10]`不改变selected，有效新买候选rank≤10，执行拒单不向更深排名回扫。100是扫描带配置，“旧A有效100 vs 动态10”不作为本窗混杂解释；旧A按实际候选均分可用现金、rank>600退出的事实不变。相同rank上界不代表完整入退政策或账户路径相同。

三只A-only赢家002176.SZ、300409.SZ、600089.SH，在旧A买入信号日动态排名也分别为2/3/2；未发单原因仍unknown。`trend_valid`是历史窗口有效性，不等于`weak=False`；post-intent现金/占用不能推断pre-intent拒单。补充依据为[有效候选核验](D:/code/cnn_evidence/dynamic_F2_six_paths_20261115_0001/EFFECTIVE_CANDIDATES_ADDENDUM.md)，SHA256 `a2aa24adaaa2c36fdfc4ca5ed5d19517a914c17f1f8b01c8b8d041f6bbd3d085`；这是冻结源码接线与保存路径的核验，不是新运行时类采证，不选择或授权新的策略实验。
