# 工程总图 ENGINE_MAP（2026-10）

> `train.py` 默认使用 `relative` 归一化、80 列特征和 10 个交易日的收益标签（H10）。52 类训练损失为 EMD（Earth Mover's Distance）。
> `scripts/run_backtest.py` 通过 `backtest/cnn_adapter/` 回测只做多的策略。`rolling` 每日按前 N 名调整，`target` 按买入带和退出阈值调整。预测标签的期限由 H10 表示。[固定与历史费率](evidence_guide.md#数据交易费用与收益边界)
> 前瞻样本范围与当前验收状态见 [策略现状](../README.md#策略现状)。主基线权重位于 `artifacts/baseline/b4060_robust_v2/`；`logs/` 不入库（`KEEP/baseline/` 除外）。

## 1. 工程链路

| 层 | 文件 | 职责 |
|---|---|---|
| 入口 | `train.py` | 主链路从 CLI 到配置、数据、模型及 Trainer，`featurenum` 由数据派生。`train_retail.py` 为独立零售实验入口。 |
| 配置 | `config/defaults.py`、`config/paths.py` | `NORMALIZE=relative`、`BINS=linspace(-0.38,0.38,51)`、`AdamW 3e-4`、`SEQ60/H10`；跨平台路径与 `QUANT_*` 环境变量集中于 `paths.py` |
| 数据 | `data/dataset.py`、`reader.py`、`cs_mkt.py`、`schema.py`、`scaler.py`、`rolling_scaler.py`、`feature_cache.py` | 流式读 Parquet，过滤非交易行，计算特征并构造窗口（若上游已含整组预计算面板列则旁路消费）。窗口历史补齐行不作标签日。归一化特征使用 `v3_relative_groups` 缓存格式。[列序与变换](per_code_normalization_spec.md) |
| 模型 | `models/cnn_transformer/model.py`、`retail_friendly/` | CNN[k1,3,5,7,10]+Transformer(d256/n8/L4)；零售BCE pos_weight=2 |
| 损失 | `criterion/emd_loss.py`、`dual_loss.py`、`gate_loss.py` | 默认EMD(p2+smooth0.1)，双头λ0.2；可选 `GateLoss`（交易门头加权 BCE） |
| 训练 | `training/trainer.py`、`factory.py` | 从配置读取并确保 `run_log_dir` 存在，使用早停与 `CosineWarmup` 调度器。可显式选择 `--scheduler ReduceLROnPlateau`。 |
| 回测 | `backtest/cnn_adapter/` | `rolling` 按每日 Top-N 调整，`target` 按买入带和退出规则调整，信号后按可执行开盘撮合。H10 是预测标签期限。 |

## 2. 评估脚本与历史研究目录

生产（`scripts/`）：`run_backtest.py`（真实引擎）、`eval_bins_mapping.py`
（推理出`preds_full*.npz`四键`exp_ret/true_ret/dates/codes`）、
`eval_three_way.py`（截面复核基准）、`analyze_preds.py`、`plot_topn_curve.py`。
`frozen/` READ ONLY禁import。

2026-10 研究快照：`research/m_research/scripts/` 中的 `m00_build.py`、`m05_risk.py` 和 `dt_*`，以及
`research/goal_repro/r1~r3`（树复现）、`research/precision/`、
`research/alpha_attribution/`、`research/unified_recalc/`、
`research/market_neutral/`。当前实验入口见[实验计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)。

## 3. 文档入口

[运行契约](../AGENTS.md) · [归一化规范](per_code_normalization_spec.md) · [当前实验计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划) · [历史训练快照](../README_TRAINING_CHAIN.md)

## 4. 实验治理（注册表为准，此处只留规则）

> `research/README.md` 是历史实验注册表。现行验收条件见[证据导航](evidence_guide.md#工程检查与正式验收)。
> 规则：脚本+小json/csv入库；`*.npz/parquet/pth`一律不入库；各研究目录与
> `scripts/frozen`为只读快照（ruff exclude），生产禁import；`__pycache__`不入库。

## 5. 历史资产

| 资产 | 状态与入口 |
|---|---|
| 主模型预测与回测 | **历史，验收失效。** `logs/preds_full*`、`bt_2026_final_*/` 使用含财务前视的旧 F60。 |
| 树模型文本证据 | **本机可读。** `logs/tree_verify/REPORT.md` 由 Git 忽略。版本化结论见[树模型对照](prediction_target_and_tree_2026.md)。 |
| 树模型预测与指标 | **历史，旧产物已删除。** `logs/tree_verify/` 下的旧 NPZ 和指标表需重算。复跑 `alpha_m.py` 前须生成对应预测缓存。本机文本证据另存 `D:/code/cnn_full_20260905/logs_tree_evidence_20261030/`。 |
| 树模型重建摘要 | **历史，不可恢复。** `logs/tree_rebuild/SUMMARY.md` 已删除，未找到副本。 |
| 市场项与零售档案 | [市场项研究](../research/m_research/REPORT.md) · [零售冻结记录](../paper_jkx/STATE_FREEZE.md) |
| 其他本机研究输出 | `logs/m_research/`、`%TEMP%/{unified_recalc,market_neutral}/` 为历史产物位置，结论见[研究注册表](../research/README.md)。 |

日志保留与轮转见[日志约定](../log_manager/AGENTS.md)。

## 6. 研究结论入口

当前结果与正式验收边界见 [策略现状](../README.md#策略现状)。历史模型和信号实验见 [研究注册表](../research/README.md)。

## Backtest-core wheel

CNN 的 `pyproject.toml` 和 `uv.lock` 锁定 `wheels/backtest_core-0.3.2-py3-none-any.whl`。发布源码提交为 `1ba5fea`（`../backtest-core` 的 `v0.3.2` tag，含 `ext/ashare_ca` 独立扩展 `EXT_VERSION = 0.2.1` 及 SQLite 只读 URI `%`/`?`/`#` 转义修复；前序 `0.3.1` 合入点 `4717d58`、`0.3.0` 合入点 `7c86e9d`、加固点 `d38707f`、`0.2.3` 合入点 `8ad59b9`）。wheel 中 73 个 Python 模块与 `1ba5fea` 源码统一换行符后逐字节一致。wheel SHA-256 为 `17eec2682784796631d61fa309a0db6abf081f066e31b0ccb57790735721b8a3`。CNN 运行时从环境安装的 wheel 加载，编辑源码仓后需要重新发布才会影响 CNN。旧 `backtest_core` wheel（`0.1.3`/`0.2.2`/`0.2.3`/`0.3.0`/`0.3.1`）与 17 个纯 re-export shim（`backtest/cnn_adapter/ca/` 10 个、`tax_ledger/` 5 个、`tax_execution.py`、`tax_cash_policy.py`）已退役删除，仅保留 `0.3.2` wheel 与 `tax_ca_runner.py` 适配器；`w1_prefix/prefix_attestor.py` 的冻结 SHA-256 清单保持原样。

升级 wheel 时，先在独立开发环境中更新 core 的包版本，运行发布测试，并执行 `uv build --wheel` 生成 `dist/backtest_core-<版本>-py3-none-any.whl`。将新文件放入 CNN 的 `wheels/`，更新 `pyproject.toml` 的 `[tool.uv.sources]` 路径，用 `uv lock --upgrade-package backtest-core` 更新锁文件。随后在非共享验证环境同步依赖，核对 `backtest_core.__file__` 指向该环境的 `site-packages` 及版本，运行 CNN 定向回归。提交时一起纳入 wheel、配置与锁文件。历史报告仍以各自注明的 core 版本为准。
