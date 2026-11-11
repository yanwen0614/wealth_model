# 滚动实验执行脉络与证据索引

对应会话：`ses_e6d97d121ffekUjUa8nGBj5vWb`。记录范围为2026-10-31至2026-11-04；磁盘核查截至2026-11-04 11:25。原会话仍在推进，本文是有明确截止时间的研究快照。结论与方法审查见 [结果报告](walkforward_review_20261104.md)。

> **复现状态说明**：本文引用的 `wt-r/tmp/`、`wt-s/tmp/out/` 等 worktree 临时证据
> （`run_t1.log`、`permB_t1.json`、`permB_f60.json` 等）未归档，对应 worktree 已清理，
> 文件均不存在。下表路径是当时的记录，不构成当前可执行的入口；结论以留存产物为准。

## 1. 用户目标

利用现有数据得到可执行股票策略：真实税后回测收益非负、严格跑赢同期沪深300、任意交易日持仓不超过10只。数据目标截止2026-09-30，要求无未来函数，半年训练加early stop加半年测试及参数稳定性分析；并行修改使用worktree。

现有代码实际是 expanding 训练、半年val、半年test，属于必须披露的协议差异。F1–F8为验收折，F9/F10因跨烧样本只作诊断。

## 2. 执行脉络（按依赖顺序）

| 环节 | 实际执行与发现 | 可保留的结论 |
|---|---|---|
| 初始排查 | 识别旧2025预测含验证期选择、导出脚本H默认值、fullB邻域缺口 | 这些提议未全部落实，不能记为完成 |
| 数据边界 | 旧F60止于2026-08-31，可算标签止于08-14；F9/F10排除出验收 | 后续PIT/T1延伸至09-30，不能继续沿用旧边界 |
| 滚动链路 | 实现8折训练、预测、target/rolling全网格、分批族 | test窗口不重叠；实际训练窗扩张 |
| 内存与采样 | 多折并行耗尽内存，改串行；补传每股250窗口；改流式parquet | 下采样约1.25M窗；流式峰值13.81→8.70GB，逐位对照一致 |
| 因果探针 | dataset截断不变性、折边界、后视滚动通过；排查macd偏移 | 只覆盖被测管线，不能排除源头因子前视 |
| GPU画像 | loss权重跨CPU/GPU同步及大量小kernel；另测loss_on_device、batch1024 | F7性能探针552→220秒/epoch，不能直接推断策略收益 |
| 旧8折 | 收益汇总与稳定性分析完成 | 曾报告7/8联合通过，但稳定性失败；后来源数据证实含泄漏 |
| 基准复核 | 发现77天折间缺口被跳过，指数漏计+27.37%；年化期数不一致 | 声明窗/实际窗/同期数及全期对账需同时保留 |
| 财务PIT | 去重只保留最新版本导致历史重述前视；源头改为逐公告版本as-of | 旧F60不可验收；000012.SZ历史数值形成具体反例 |
| PIT重跑 | 新数据延伸至2026-09-30，完成10折 | 验收6/8，参数稳定性失败；公告当日生效仍有问题 |
| 公告T+1 | 修复次日可用性并重建数据，继续T1重跑 | 当前应引用T1数据；PIT版不能冒充T1 |
| 中断恢复 | F5回测、F6训练等失败后补跑；F7已有checkpoint被恢复器当作训练完成 | F7缺身份和完整早停证据，产物存在不等于流程完成 |
| 信号解释 | 日度top10检验与慢换手target策略不等价；补股票标签置换真实回测 | T1每折200次Null B，3/8达单折5%显著性 |
| 诊断补跑 | F9完成；F10于11-04 11:14:45记录全链路结束 | 都不进入F1–F8验收分母 |

## 3. 三轮产物根目录

以下均为本机路径；worktree目录不是主仓日志的副本。不要在清理worktree前丢弃这些证据。

| 名称 | 绝对路径 | 关键文件 |
|---|---|---|
| 旧F60 | `D:/code/cnn_full_20260905/cnn/logs/walkforward/` | `F1..F8/backtest.json`、`preds.npz`、`summary.json`、`staged_summary.json`；旧基准口径 |
| PIT | `D:/code/cnn_full_20260905/wt-m/logs/walkforward_pit/` | `F1..F10/`、`summary.json`；无T+1修复 |
| T1 | `D:/code/cnn_full_20260905/wt-r/logs/walkforward_t1/` | `F1..F10/`、`summary.json`、`period_summary.json`、`staged_summary.json` |
| T1临时证据 | `D:/code/cnn_full_20260905/wt-r/tmp/` | `run_t1.log`、`perm_null_b.py`、`permB_t1.json`、`permB_t1.log`、`compare_rounds_nullb.py` |
| PIT股票标签置换 | `D:/code/cnn_full_20260905/wt-s/tmp/out/` | `label_F*.json`；与wt-r的T1检验区分 |
| 旧数据声明窗重算 | `D:/code/cnn_full_20260905/wt-r/tmp/f60_rebased.json` | 用于同口径比较，不会消除旧数据泄漏 |

T1每折通常应有 `run_s42/config.json`、`run_identity.json`、`epoch_metrics.json`、`training.log`、`best_model.pth`，以及折目录下的 `preds.npz`、`preds_meta.json`、`backtest.json`、`staged_backtest.json`。F7的身份与逐轮指标缺失，是当前特殊缺口。

## 4. 数据身份

| 版本 | parquet绝对路径 |
|---|---|
| 旧F60 | `Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet` |
| PIT | `Z:/dev/train_data_pit/train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet` |
| T1 | `Z:/dev/train_data_t1/train_data_v1_F60-0f3a9834_20130101-20260930_a47e233c2120.parquet` |

PIT/T1均为12,363,396行、70列，行数相同不代表值或可用性口径相同。文件名片段不能代替完整文件SHA；复现时需核对保存的 `run_identity.json` 与实际文件指纹。F7缺失该身份文件。

## 5. 主要数字的核对位置

| 报告内容 | 证据位置/字段 |
|---|---|
| T1逐折收益、持仓、通过数 | `summary.json` → `per_fold.*.target`、`criteria.target.c4_pass_folds` |
| 同期数超额 | `per_fold.*.target.excess_align` |
| 参数稳定性 | `criteria.target.c7_detail`、`c8_spearman_mean`、`c9_plateau_range_max` |
| 累计+261.99%、连续年化+37.89% | `period_summary.json` → `period.matched`、`period.continuous` |
| 缺口77日、指数+27.37% | `period.gap_days_total`、`gap_benchmark_cumulative` |
| 分批极差23.09pp | `staged_summary.json` → `c13_max_excess_range`；该文件使用实际窗基准 |
| Null B各折p值 | `tmp/permB_t1.json` → `folds.F*.p_one_sided`、`null_stats`、`real` |
| F7中断及跳过训练 | `tmp/run_t1.log`：11-04 01:41:29训练exit=−1，04:15:11跳过已有训练产物 |
| F10最终完成 | 同日志：11-04 11:14:45 `run=True preds=True bt=True staged=True` |

日度检验另见 `perm_test_t1.py` 与 `perm_t1_F*.json`；不能替代 `permB_t1.json`。证据分散在 `tmp` 并不表示未运行，但未完成固定归档和哈希清单前，长期复现仍有风险。

## 6. 文档使用边界与未完成项

- `walkforward_prereg_20261101.md` 是冻结协议，保留原文；其中旧F60边界描述不代表T1当前边界。偏差在结果报告披露。
- `walkforward_validation_20261102.md` 保留为旧F60历史对照，不以新数字覆盖旧实验身份。
- `causality_audit_20261101.md`、`data_boundary_20261101.md` 继续承载专题证据；本索引不将管线测试扩大解释为全源数据保证。
- 预测名单因果性需单独补证：`eval_bins_mapping.py:266–305` 复用带标签数据集，推理只遍历 `ds.index`；`reader.py:568–587` 建索引要求未来标签可得。该机制主仓与T1工作树均存在，下游adapter不读标签不足以排除此处样本选择问题；收益影响未量化。
- H工程已经实现：三个导出脚本使用 `PREDICTED_HORIZON`，`load_preds` 有parquet时反推标签H，无parquet时仅warning；walkforward有独立excess自证。fullB邻域、R1/R2双轨和额外seed没有获得完整交付证据，不能与已修复H工程混为一组待办。
- 退市/生存偏差与陈旧估值是已提出但未在本次核查闭环的风险；需要专项证据，不直接断言其收益影响大小。
- 当前整理只新增结果报告、证据索引并更新导航，未修改训练/回测代码、冻结协议或正在执行的原会话任务。

## 7. 交易执行专项审查证据

两份报告均使用实际安装core 0.1.1，审查脚本、实测JSON与日志仅写入各自独立目录，未覆盖原实验产物。代表折回放精确匹配既有结果；不等于已完成全8折真实原始价账户重建。

| 范围 | 报告与关键证据 | 核查内容 |
|---|---|---|
| 重点1–3 | `D:/code/cnn_full_20260905/cnn/tmp/execution_review_a_20261104/REPORT.md`；`verification.json`、`price_samples.json`、`unknown_limit.json`、`F1_historical_resolver_counterfactual.json` | raw/复权单位实证、公司行动启用状态、F1重放、历史费用反事实、限价未知语义与ST/IPO边界 |
| 重点4–6 | `D:/code/cnn_full_20260905/cnn/tmp/execution_review_b_20261104/REPORT.md`；`validation.json`、`F6_replay.json`、`derived.json`、事件与快照JSON | F6逐日与逐股对账、force残仓、停牌估值、执行降级与时区、实际账户集中度及板块暴露 |

## 8. 主会话及子会话覆盖补充

主会话197条可见消息与31个直接子会话分开核查；接口提供user/assistant正文，不包含每次工具调用的全部原始日志，因此关键声称另用代码与产物验证。覆盖清单：

- `tmp/execution_review_a_20261104/SESSION_COVERAGE.md`：15个早期子会话，含H工程、因果审计、分批设计、内存优化、旧F60对抗审计；明确区分只交进度与最终交付。
- `tmp/execution_review_b_20261104/SESSION_COVERAGE.md`：16个后期子会话，含PIT/T1源层门禁、固定股票名单、置换归因、新稳定性报告及其复核。
- `D:/code/cnn_full_20260905/wt-t/docs/research/stability_and_loss_20261104.md` 已交付，含val推理、参数诊断、门控和替代策略探针；不能再统一标为未做。该报告部分净值期数、统计解释与启用状态有误，使用时须同时参见主review§9，不能直接摘取“用户语义通过”“所有rolling含前视”等结论。

已有但未接入F80 T1的能力：`scripts/generate_walkforward_signals.py` 有不依赖未来标签的信号生成，但105行拒绝cs/mkt，只接受F53/F29/F4；`docs/research/20261026/z_corporate_actions_audit.md` 有两项权益事件、四组预设持仓夹具的raw账务证据，不是全8折真实税后策略回测。

源财务门禁见 `D:/code/quant/tmp/t1_gate_report.txt`：372组PIT截断、独立975事件检查、653公告锚点、195股源库重建、9061+2700格截断属于不同测试口径。T1代码及迁移/ORM已提交 `333b65f`；文件名中的 `a47e233` 不是该T1实现提交。门禁已有同日多期公告3.04%差异格非纯平移记录，不应隐去。源股票名单见 `D:/code/quant/tmp/export_t1_stream.ps1:11` 使用 `codes_f60.txt`；下游 `excluded_codes.json` 的 `excluded=[]` 与源头缺席名单不同。
