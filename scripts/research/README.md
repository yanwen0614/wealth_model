# 研究脚本与证据索引

本清单记录显式研究工具及其当前状态。没有一个条目是默认生产 backtest 入口。

## 滚动验证（walkforward）工具链

按预注册 `docs/research/walkforward_prereg_20261101.md` 实现，四步流水线。权威数据是 PIT 版
`Z:/dev/train_data_pit/train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet`（各脚本的 `--parquet` 缺省仍是
`config/defaults.py` `DEFAULT_PARQUET` 指向的旧 F60，跑验收必须显式传 PIT 路径）。

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `walkforward_folds.py` | 折定义与一致性校验（`train_end < val_start <= val_end < test_start <= test_end`）；纯定义，不训练不读数据 | `logs/walkforward/folds.json` |
| `walkforward_train.py` | 按折训练单模型；早停指标为 val RankIC（非 `Trainer` 的 val loss）；`--all` 串行跑全折 | `logs/walkforward/F{k}/run_s{seed}/`（`best_model.pth` / `config.json` / `epoch_metrics.json` / `run_identity.json`） |
| `walkforward_eval.py` | 导出 test 窗 preds 并跑 §4 参数网格；`--summary` 计算 §5 十条判据 | `F{k}/preds.npz` / `preds_meta.json` / `backtest.json`，`summary.json` |
| `walkforward_actions.py` | 原始价执行上下文：ST 名册（`history_status`）、除权参考价（`forward_factor` 观测跳变）、公司行动（`dividend` 表）；因子跳变只作异常检测——表内比例冲突的事件**隔离**（`isolated_events`），不生成权益。现金分红为**税前**（未实现股息红利差别化个税），比例量化误差 0.005/股 ⇒ 100 股最多 0.5 股。`history_status` 是**异常事件子集 + per-code touch 水位**，缺行不可解释为正常；名册覆盖与门禁口径见 `docs/research/state_gate_20261105.md` | 由 `walkforward_eval` 写入 `backtest.json` 的 `execution` 段 |
| `walkforward_period.py` | 逐折全期拼接：`matched`（策略与基准都只用实际预测窗）与 `continuous`（基准连续持有、策略用逐折账面 NAV 连乘、空档按 0 收益）双口径 + 折间空档 + 首尾边界 + 对账残差。**逐折连乘不是连续账户**：输出显式标注 `strategy_basis`，不称可部署全期收益 | `logs/walkforward/period_summary.json` |
| `walkforward_continuous.py` | **连续账户**：一次引擎调用跑完 F1–F8，折边界只切换 preds 日期来源，账户状态（现金/持仓/冻结/成本）全程连续，折间不重新注资、不把余仓当现金；逐折切片取同一份快照序列，`strategy_span` / `benchmark_strategy_span` 同日对齐，结算缓冲期单列 `settlement_window_return` | `logs/walkforward/continuous_account.json` |
| `staged_policy_sweep.py` | 分批策略族 §8.2 全网格：16 个内部分批策略（A 档 12 + B 档 3 + C 档退化 1）+ 3 个外部对照 = 19 次运行，逐日持仓峰值复核 | `F{k}/staged_backtest.json`、`staged_summary.json` |
| `early_stop_metric_diagnosis.py` | 只读既有产物，测 val 期指标与 test 年化的 Spearman（n=8 精确置换 + Bonferroni）；给出 best-epoch 与 epoch 级两种口径、替代指标（`t1/t10/t100/head_rev/十分位单调性`）与留一稳健性 | 终端表（无落盘） |
| `f1_execution_attribution.py` | F1 单折执行路径归因：固定同一份 `preds.npz`，按 价格基准 × 费用口径 × 期末清算 跑 A/B/C（任务指定）与 D/E/H（补充正交格）；记录首笔成交分叉日账务、逐日收益差分解（持仓选择/同名收益差/残差）、拒单、封板成交审计、公司行动暴露与终值分项 | `tmp/f1attr/attribution.json` |

常用命令：

```bash
# 单折 dry-run（校验参数装配）
uv run --project . python -m scripts.research.walkforward_train --fold F5 --dry-run
# 全折训练（提速：bs1024 + loss_on_device，F7 实测 552s/epoch → 220s/epoch）
uv run --project . python -m scripts.research.walkforward_train --all \
    --batch_size 1024 --loss_on_device --num_workers 4
# 评估 → 回测 → 判据 → 全期汇总
uv run --project . python -m scripts.research.walkforward_eval --fold F5 --run logs/walkforward/F5/run_s42/best_model.pth
uv run --project . python -m scripts.research.walkforward_eval --fold F5 --backtest
uv run --project . python -m scripts.research.walkforward_eval --summary
uv run --project . python -m scripts.research.walkforward_period --mode target
# 连续账户（折间不重置资金；耗时长，建议 tmux）
uv run --project . python -m scripts.research.walkforward_continuous
```

**收益口径**：每次回测的 `account_evaluation["total_return"]` 是**账面 NAV 总收益**
（含未实现持仓市值），本身正确。`CnnBacktestOutcome.account_semantics` 另给分项：
`nav_total_return` / `cash_only_total_return` / `realized_pnl` / `cash_balance` /
`unrealized_market_value` / `stale_marks`（距最后有效收盘天数）/
`delisted_or_suspended`（估值日无有效 bar）/ `missing_marks`（被剔除出 NAV）。
「NAV 与现金的差额」只能称账面−纯现金口径差，**不是虚增收益**；
`end_state.carry_policy="carried_positions_not_converted_to_cash"` 表明余仓按股票携带。

`--backtest` 默认 `--price-basis raw`：成交价/估值/整手/涨跌停网格全部取原始价
`Z:/dev/kline/day`，并接 ST 名册与公司行动账务。`--price-basis adjusted` 复现旧后复权
链路，仅供口径对照，**不可用于验收**（后复权的分网格与原始价格网格不等价，
F5 实测旧链路有 371 个 code-day 原始已封板却被放行）。

提速开关（默认全关，是否启用记入 `run_identity.json`）：`--loss_on_device` 把 criterion 搬到训练设备，
消除每步 loss 的 D2H/H2D 往返，单步 loss 与 CPU 路径逐位一致；`--batch_size` 提高单步吞吐
（模型 launch-bound，256→1024 实测 GPU util 36%→76%），但会改变训练动力学，需按 linear scaling
rule 调整 lr，与既有结果不可比。

其他研究工具：`neighborhood_validation.py`（2025 参数邻域）、`neighborhood_stability.py`（剔除最佳月稳定性）。
其证据索引与工作树退役记录如下。

**费用口径（2026-11-05 起）**：`walkforward_eval.py` / `neighborhood_validation.py` /
`staged_policy_sweep.py` / `vol_target_sweep.py` 默认只固定券商佣金假设（买卖万2、最低 5 元），
印花税与过户费由 `backtest.cnn_adapter.historical_costs.build_cost_resolver` 按**每笔成交的执行日**
逐笔解析（印花税 2023-08-28 前 0.001、之后 0.0005；过户费 2022-04-29 前 0.00002、之后 0.00001）。
`--fee-mode static`（或 `fee_mode="static"`）保留固定最新费率，**仅用于复现 2026-11-05 之前的旧对照**，
不得用于新验收——它会把 2021–2023 折的印花税少计一半、过户费少计一半。

## 2026-10-30 工作树退役后的资产状态
外部材料路径均相对 `C:/Users/yanwen/AppData/Local/Temp/opencode/`；这些目录只是只读证据（报告、日志、清单），
不等于可运行代码，也不等于当前源码身份。

## 2026-10-30 工作树退役后的资产状态

2026-10-30 工作树退役时，一部分研究源码确未入库、随树删除；其中 18 个文件已事后从会话数据库 `opencode.db` 快照恢复并随提交 `8cd25a9` 入库。本节区分「已恢复但还跑不通」与「仅只读证据」，不把「源码可查」写成「工具链可用」。外部材料路径均相对 `C:/Users/yanwen/AppData/Local/Temp/opencode/`；这些目录只是只读证据（报告、日志、清单），不等于可运行代码，也不等于当前源码身份。

2026-10-30 三棵 CNN 研究工作树已删除，worktree 与 `research/*` 分支一并删除，未生成也未保留任何 ZIP 归档：

- `corporate-action-fix-20261027`
- `w1-fractional-scenarios-20261028`
- `validation-2025-restricted-20261029`

主区现在只有 `D:/code/cnn_full_20260905/cnn`，分支仅 `main` 与 `feature/rolling-normalization-cnn`；退役当时 HEAD 为 `997bc71`，其后有恢复与收口提交，当前值以 `git log --oneline -1` 为准。资产分四类：

- 可复用：已随合并提交进入主区、可直接按主区路径引用并可运行的模块（见「主区已提交模块」）。
- 已恢复但接口未齐：源码已由 `8cd25a9` 入库、可查阅可演进，但缺 W1 版依赖导致按当前 HEAD 跑不通（见「已恢复的 W1 / 2025 研究源码」）。
- 确实无法回收：8 个 W1 版依赖模块，`git log --all` 0 命中，`raw_patches/` 621 补丁不含（见同节末）。
- 仅只读证据：外置审查/交付目录中的报告与日志仍在，是时间点冻结结论，与已入库源码互为交叉校验。

## 已恢复的 W1 / 2025 研究源码（可查阅，但当前跑不通）

恢复代理以只读方式访问 `C:\Users\yanwen\.local\share\opencode\opencode.db`，以 `read` 文件快照为字节级基线、重放其后变更事件，重建全部 18 个目标文件，提交 `8cd25a9`（6382 行新增），逐字节比对 MANIFEST 为 18/18 一致；`ff7e606` 再为 `run_2025_restricted.py` 加 `# noqa: I001` 守 CI 零告警。证据目录 `recovered_w1_20261030/`（`MANIFEST.json`/`REPORT.md`/`raw_patches/`/`recovered/`）。

已入库、可按主区路径查阅的源码：

- `backtest/cnn_adapter/fractional_scenarios.py`
- `backtest/cnn_adapter/fractional_prefix_gate.py`
- `backtest/cnn_adapter/fractional_scenario_cli.py`
- `backtest/cnn_adapter/prefix_attestor.py`
- `backtest/cnn_adapter/prefix_ledger_verifier.py`
- `backtest/cnn_adapter/validation_2025_bridge.py`
- `backtest/cnn_adapter/validation_2025_execution.py`
- `scripts/run_2025_ab_execution.py`
- `scripts/run_2025_restricted.py`

对应测试同样已入库：`test_fractional_scenarios.py`、`test_prefix_attestor.py`、`test_prefix_ledger_verifier.py`、
`test_validation_2025_bridge.py`、`test_validation_2025_execution.py`、`test_2025_restricted.py`、
`test_2025_restricted_fix2.py`、`test_2025_restricted_fix3.py`、`test_ca_evidence_adapter.py`。

**恢复 ≠ 可用。** 恢复出的是 2026-10-29 08:00 会话被中止时的真实未完成状态。按主区当前 HEAD 实测：`test_fractional_scenarios` 为 OK(skipped=7)——7 个用例依赖 W1 版 `staged_candidate_runner`/`staged_production_inputs` 接口（`fractional_scenario` 参数、prefix proof 前置门禁、`--prefix-stop-after-close`/`--information-cutoff` CLI），被显式 `@unittest.skip`，属**跳过而非通过**；`test_prefix_attestor` 1 error、`test_prefix_ledger_verifier` 1 error（pin 陈旧，删除前冻结于 07:00、被 pin 文件 07:58 被改；两个 pin 世代互相矛盾）；`test_2025_restricted*` 与 `test_ca_evidence_adapter` 全部报错，形态是运行期 `FileNotFoundError`（按绝对路径读已退役树或只在 `Temp/opencode` 下的契约文件；具体缺失项随工作区改动而变，以实时运行输出为准）。`test_validation_2025_bridge`(17)/`test_validation_2025_execution`(4) 全绿。

**确实无法回收的 8 个 W1 版依赖模块**（缺它们就无法跑 W1 条件模拟）：`staged_candidate_runner`、`staged_production_inputs`、`corporate_action_context`、`historical_costs`、`staged_order_strategy`、`raw_market_provider`、`raw_market_inputs`、`corporate_action_snapshot_loader`。区分要点：主区现有同名模块**已入库可复用**，但 W1 树上的**那版接口**在 `git log --all` 0 命中、`raw_patches/` 621 补丁中无记录。不得把主区版本套上 W1 名号后声称 W1 工具链已恢复。这些脚本仍全部不属于生产默认 backtest 入口。

## 主区已提交模块（可复用）

以下 6 个生产候选模块已合并入主区 `backtest/cnn_adapter/`，可直接按主区路径引用；对应 6 个测试同步在 `tests/unit/backtest/`：

- 原始行情通用层：`raw_market_inputs.py`、`raw_market_provider.py`。
- CA 上下文：`corporate_action_context.py`、`corporate_action_snapshot_loader.py`。
- 单窗候选 core 运行器：`staged_candidate_runner.py`。
- 冻结输入准备/编排：`staged_production_inputs.py`。

入口与证据：

- 输入准备入口：`python -m backtest.cnn_adapter.staged_production_inputs --prepare-only ...`；需完整的显式输入配置，并写入新的输出目录。
- 单窗运行入口：`python -m backtest.cnn_adapter.staged_candidate_runner ...`；属候选 API/CLI，门禁显式标注为未闭合，不能当作默认策略结论。
- 模块证据：`corporate_action_context_independent_qa_20261027/reverify1/REPORT.md`、`staged_runner_independent_qa_20261027/reverify1/REVERIFY_REPORT.md`、`staged_integration_independent_qa_20261028/reverify1/QA_REPORT.md`。机械 PASS 有边界；来源血缘与真实业绩仍未签收。

## 仅只读证据（时间点冻结结论）

下列报告记录的是当时行为与审查结论，本身不是源码，也不能据此重跑；对应源码已由 `8cd25a9` 恢复到主区，但与报告所述状态并不等价，不能互相替代：

- 2025 边界：`validation_2025_bridge_independent_qa_20261029/REPORT.md`（身份 FAIL）、`validation_2025_bridge_fix1_20261029/REPORT.md`（fix 记录与 199 项定向测试，无独立最终身份验收）、`validation_2025_bridge_delivery_20261029/REPORT.md`、`validation_2025_data_preflight_20261029/REPORT.md`、`validation_2025_ca_two_event_audit_20261029/REPORT.md`、`validation_2025_ca_evidence_adapter_20261029/REPORT.md`、`validation_2025_ab_v2_abort_audit_20261029/REPORT.md`。均无年度 A/B NAV，须继续保留 `IDENTITY_LOCAL`、`PIT_UNPROVEN`、`INCOMPLETE` 与 `actual_after_tax_target_eligible=false`。
- W1 fractional：QA `w1_fractional_scenarios_independent_qa_20261028/`、交付 `w1_fractional_scenarios_delivery_20261028/EXECUTION_REPORT.md`。floor/ceil 结果与覆盖不完整，官方配售/PIT 证明缺失。
- W1 prefix/attestor：`w1_prefix_fix5_20261028/`、`w1_dual_core_identity_fix3_20261029/`、`w1_prefix_independent_qa_20261028/`、`w1_dual_core_identity_independent_qa_20261029/`。可信 pin 仍未设定，真实多路径证明与业绩 BLOCKED。
- W1 真实前缀/ceil：`w1_real_prefix_exploration_20261029/REPORT.md`、`w1_real_prefix_independent_audit_20261029/REPORT.md`、`w1_ceil_precision_independent_qa_20261029/REPORT.md`。记录为 INCOMPLETE，无生产证明。

## 冻结的无关研究报告（主区路径）

以下内容原位于 `corporate-action-fix-20261027` 树内，该树删除后一律改用主区或外置证据路径，不再引用原 worktree 路径：

- 历史基线：主区快照 `research/goal/REPORT.md`（READ ONLY，ruff 已 exclude）与 `research/goal_repro/REPORT.md`（2026-09-28 复现）；两者都不是 CA/W1/2025 验收材料。
- 整合状态与 CA 范围：`docs/research/20261026/ENGINEERING_STATUS.md`、`corporate_action_tax_tdd_plan.md`、`staged_order_strategy_delivery.md`。
- 合并决策、排除文件与源码状态：[`docs/research/worktree_consolidation_20261030/README.md`](../../docs/research/worktree_consolidation_20261030/README.md)。该文档已随 `79cc2b7` 合并入主区；源树已删除且未归档，但其研究源码已事后恢复入库（`8cd25a9`）。
