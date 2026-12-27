# AGENTS.md

项目目标、基线策略及最新证据见 [策略现状](README.md#策略现状)。本页记录运行与开发契约。

- **运行与开发契约** · [命令](#commands) · [架构](#architecture) · [数据](#data-contract) · [归一化](#normalization) · [模型与训练](#model--training)
- **参考与历史** · [常见问题](#gotchas) · [归档](#archive)

> `train.py` 是主训练入口，默认使用 `relative` 分组归一化。默认配置见 `config/defaults.py` 的 `_BASE_CONFIG`。

## Commands

### 首次检出

**1. 安装依赖。** 使用 Python 3.12。离线安装需要仓库 wheel 和本地依赖缓存。

```bash
uv sync --offline
uv run --project . python -c "import torch, pyarrow; print(torch.cuda.is_available())"
```

**2. 跑最小门。** 用例使用 mock 或临时小型 Parquet，无需行情盘和历史证据目录。

```bash
uv run --project . python -m unittest tests.unit.test_ci_gate tests.unit.data.test_identity tests.unit.data.test_transform_kernel tests.unit.training.test_training_preprocessing tests.unit.data.test_dataset_cache
```

**3. 做训练冒烟。** 准备可读训练 Parquet 后再跑 20 股、1 epoch。Windows 的 `Z:/` 是默认查找位置，可用 `--parquet` 直接指定本地文件。把示例路径换成你的文件。

```bash
uv run --project . python train.py --smoke --num_workers 0 --parquet "D:/data/train.parquet"
```

### 调试、回归与训练

#### 数据探查与调试

以下命令均需可读训练 Parquet，按任务选择。

```bash
# 数据集探查（不训练，默认 relative；per_code/rolling 需显式 opt-in）
uv run --project . python -m data.dataset --max_codes 10 --normalize relative
uv run --project . python -m data.dataset --max_codes 20

# 数据缓存（train.py 默认开启）：关闭 / 重建新 generation / 指定根
uv run --project . python train.py --smoke --num_workers 0 --no_cache
uv run --project . python train.py --smoke --num_workers 0 --rebuild_cache
uv run --project . python train.py --smoke --num_workers 0 --cache_dir D:/tmp/cnn_cache

# 归一化模式与列子集，rolling 才使用 scope
uv run --project . python train.py --normalize relative --num_workers 0
uv run --project . python train.py --normalize rolling --rolling_scope e5 --num_workers 0
uv run --project . python train.py --feature_cols open high low close ma_5 --no-cs_rank --no-mkt_factors --featurenum 5 --num_workers 0
```

#### 回归检查

缓存定向单测使用临时数据。

```bash
uv run --project . python -m unittest tests.unit.data.test_feature_cache tests.unit.data.test_dataset_cache tests.unit.config.test_config_defaults
```

全量单测需要历史证据目录，见[常见问题](#gotchas)。

```bash
uv run --project . python -m unittest discover -s tests -t . -q
```

#### 新训练

准备训练 Parquet 后，按本机资源选择批量和 worker 数。以下两条分别示例吞吐参数与自定义日期。

```bash
uv run --project . python train.py --epochs 50 --batch_size 1024 --num_workers 4 --lr 1.2e-3
uv run --project . python train.py --train_start 2013-01-01 --train_end 2025-06-30 --val_start 2025-07-01 --val_end 2025-12-31
```

#### 静态检查

```bash
# 静态检查（T15 锁定：ruff 窄名单 select，research/goal 与 scripts/frozen 为只读快照已 exclude，零告警口径）
uv run --project . python -m compileall -q data training backtest config scripts models criterion log_manager tests train.py train_retail.py
uv run ruff check .   # 零告警；规则见 pyproject.toml [tool.ruff.lint] select/ignore（DTZ005/TRY004/BLE001 系既有 noqa 约定，只加不删）
```

历史按折复现按冻结 `config.json` 绑定参数。v2 半年主档实跑为 batch 1024、workers 2、lr `1.2e-3`。日期检查、预检和回放入口见[研究脚本](scripts/research/README.md#按任务选择入口)。

## Architecture

- `train.py` 主训练入口使用 `ParquetDataset`、`data/reader.py`、`data/scaler.py`、`CNNTransformer` 和 `Trainer`，默认损失为 `EMDLoss`。`train_retail.py` 用于独立零售实验，`scripts/research/walkforward_train.py` 用于按折训练。[D0 与 v2 协议](docs/evidence_guide.md#折集训练窗与策略)
- `data/reader.py` 默认通过 `read_parquet_streaming` 按 row group 读取，在 Arrow 层过滤 `is_trading` 并按 `kline_time` 下推裁剪。`read_parquet_table` 保留作全表对照，`past_only_v1` 使用 `read_training_positions` 读取所选历史与区间行。
- cs_rank / mkt 截面计算已拆到 `data/cs_mkt.py`（`compute_cross_sectional_rank` / `compute_market_factors`），`ParquetDataset` 上的同名静态方法仅为薄包装。
- 最小门覆盖 `test_ci_gate`、identity、kernel、preprocessing 和 dataset-cache 五个模块，使用 mock 或小型 Parquet；worker 数由相关用例设置。CI 定义了 Ruff、pytest 和三模块 50% 覆盖率检查，目前安装步骤缺少测试依赖。本地完整训练链路可用 `train.py --smoke` 检查，需要本地 Parquet。[CI 缺口](docs/implementation_issues.md#ci-最小门缺少运行依赖)
- `pyproject.toml` 定义 `torch` 按平台切 `cu130(win)/cu126(linux)`，`amazingdata`/`tgw`/`backtest-core` 均指向 `wheels/*.whl` — 删除或改路径会使 `uv sync` 失败。
- `data/test/train_data/*.parquet` 与 `logs/` 被 `.gitignore` 忽略（大文件不入库）；当前主基线封包权重单独存放并入库于 `artifacts/baseline/b4060_robust_v2/`（[说明](artifacts/AGENTS.md)）。

## Data Contract

- 默认数据路径由 `config/paths.py` 统一解析（Windows 默认根 `Z:`，Linux 默认 `~/code/quant-data`，支持 `QUANT_Z_ROOT`/`QUANT_DATA_ROOT`/`QUANT_TRAIN_PARQUET` 等环境变量覆盖）。`DEFAULT_PARQUET` 优先指向 `dev/train_data_t1_v2/v14_panel/train_data_v1_F60-883a62c3_20130101-20260831_2fb22cbff370.parquet`（存在时），否则回退至 `train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`（截至 2026-09-30，12,404,539 行 × 70 列，有已确认财务公告日前视）。8 月历史文件另列为 `LEGACY_PARQUET_WITH_LOOKAHEAD`。`data/reader.py` 的 `filter_is_trading` 过滤 `is_trading=False` 的行；parquet 含整组 `cs_*`/`mkt_*`/`g9_observed_mask` 时按列名直接旁路消费预计算面板列（缺列整组回退重算）。[数据记录](docs/research/d0_gate_table_20261106.md) · [重建状态](docs/evidence_guide.md#数据交易费用与收益边界)
- 文件名中的 F60 是导出因子集合的命名。`train.py` 的 `F=80` 是组装后的模型输入列数，含原始特征、共享标记、截面排名和市场因子。[输入维度](docs/per_code_normalization_spec.md#输入维度)
- 标签 `data/labels.py` `_future_ret_open_open` 实现 `future_ret[t]=open[t+1+horizon]/open[t+1]-1`（horizon=10），`np.digitize(BINS)` 52类，`BINS=linspace(-0.38,0.38,51)`（`config/defaults.py` `DEFAULT_BINS`）。窗口 `[s,s+60)` 取末日 `y`。
- **窗口历史补齐（context）**用 `start_date` 前的历史行构造首批输入窗口，禁止 context 行成为标签日。**滚动统计量预热**决定 rolling 如何变换数值，有效观测不足 120 个时用本折训练期冻结的回退统计量。[上限与实现](docs/per_code_normalization_spec.md#5-实现映射)
- `max_windows_per_code` 是每股有效窗口的采样上限，也是缓存键的一部分。训练入口默认 `None`，滚动训练脚本的 CLI 默认 250，各次实验以运行配置为准。[历次取值](docs/evidence_guide.md#每股窗口上限)

### 历史成员选择

默认 `legacy_future_live_v1` 先取区间起始日及其后有可用行的证券，再用这份名单筛选起始日前的历史行。它会影响早期截面排名和市场因子。`past_only_v1` 改用已有历史决定补齐成员，适用于 `relative` 的 60 日按折训练及其匹配的全日历推理。它处理成员选择，财务源数据的时点可得性仍需独立修复。[窗口规则](docs/per_code_normalization_spec.md#5-实现映射)

```bash
uv run --project . python -m scripts.research.walkforward_train --fold F3 --fold-set v2 --train_protocol half_year --context-membership past_only_v1 --no_cache --out-root logs/f3_past_only --dry-run
```

预检需要可读 Parquet，可用 `--parquet` 指定。正式训练使用独立输出目录，去掉 `--dry-run`。

## Normalization

- `data/schema.py` 定义 P/R/N/G 四组。默认每个证券日只输出一列 `g9_observed_mask`，输入检查覆盖填零前的 N12 + G6。R 组非有限值填 0，R 组没有专用缺失标记。早期财务列覆盖率见[历史核查 §1.4](docs/research/FINAL_STATUS_20261108.md)。[缺失与共享标记](docs/per_code_normalization_spec.md#4-缺失分级per-code-内)
- `data/scaler.py` 的 `COLUMN_RULES` 定义固定变换。P 组计算 `x/close[t-1]-1` 后裁剪至 `±5`，可按模式加入稳健标准化。R 组用 `clip(asinh(x·scale),±5)`（`amihud` 的 `scale=1e12`），N 组裁剪至 `[0,1]`，G 组按固定区间裁剪。`--normalize rolling --rolling_scope e5` 将 G 组改为滚动分位数限幅。`column_rule` 和 `column_group` 遇到未知列报错。
- **相对昨收变换**指 `x/close[t-1]-1`，适用于三种模式的 P 组。`relative` 是模式名，使用无拟合统计量的 `RelativeScaler`，直接计算相对昨收值并裁剪。`none` 仅供明确实验。
- **模式对应的复用规则**：`per_code` 仅在本折训练集拟合，验证和评估载入该折 scaler，未见股票用训练期 `global_stats`。`rolling` 复用本折训练期保存的 rolling 身份和冻结回退 scaler，滚动统计仍按当日可见历史计算。两种模式都只在训练侧拟合静态统计量。
- `--rolling_scope` 仅在 `--normalize rolling` 时决定滚动列集。`e0..e5` 对应 0/18/18/21/24/30 列，rolling 默认 `e5`。rolling 的 `e1` 和 `e2` 列集相同。实验臂 E1 的静态语义来自 `--normalize per_code`。[矩阵设置](docs/per_code_normalization_spec.md#51-rolling-实验边界)
- 版本：`SCALER_VERSION=v4_per_code`、`TRANSFORM_VERSION=per_code_transform_v4`、`_RollingDatasetState.PAYLOAD_VERSION=v2_rolling_state`。`CACHE_FORMAT_VERSION=v3_relative_groups` 是三种归一化共用的特征缓存格式名，模式与训练统计身份由缓存键区分。[缓存契约](docs/per_code_normalization_spec.md#5-实现映射)

### 概念速览

- **P 组（18 列）**：价格量纲列用 `x / close[t-1] - 1` 表示相对昨收的偏离，`x` 为当日 `close` 时即日收益率。
- **R 组（16 列）**：包括 ROE、净利率、ROA 和部分量价比率，通常用 `asinh` 压缩极值并裁剪，缺失填 0。
- **N 组（12 列）**：已有界的量价指标裁剪到 `[0,1]`。
- **G 组（6 列）**：衍生指标通常采用固定裁剪，rolling 的 `e5` 改用滚动分位数限幅。

三种模式的主要区别是 P 组使用的统计量：

- `relative`（默认）：相对昨收 → 裁剪，无需拟合。
- `per_code`：相对昨收 → 用本折训练统计量做稳健标准化 → 裁剪。
- `rolling`：入选 P 列使用截至当日的滚动统计量做稳健标准化，再裁剪。R、G 列按 scope 决定是否滚动限幅。[处理顺序](docs/per_code_normalization_spec.md#3-per-code-语义)

## Model & Training

- 主链路默认 `featurenum=80, seq_len=60, num_classes=52, d_model=256, nhead=8, layers=4, kernels=[1,3,5,7,10]`。`ParquetDataset.num_features` 决定实际输入维度。所有归一化模式下，显式 `--featurenum` 与实测不符均报错；模型配置中的占位值按实测回填。
- `Trainer` 从 `config["run_log_dir"]` 取运行目录，并在初始化时确保目录存在。主入口先由 `LoggerManager` 创建运行目录。[日志写入和轮转](log_manager/AGENTS.md)
- 训练默认超参：`AdamW(lr=3e-4, wd=1e-5)` + `EMDLoss` + `CosineWarmup` 调度器（`training/factory.py` `build_optimizer_scheduler`，`WARMUP_EPOCHS=3` 后余弦退火；`config/defaults.py`；E0–E5 矩阵统一 `--lr 3e-4`）。
- `train.py` 默认 batch 256、lr `3e-4`。新训练可参考 batch 1024、workers 4、lr `1.2e-3` 的吞吐示例。批量大小改变梯度噪声和每轮更新次数，复现时使用原运行配置。[性能实测](docs/research/perf_profile_20261104.md)
- `.python-version` 锁定 3.12；`training/early_stopping.py` 用 `np.inf`（`np.Inf` 在 numpy2 已移除）；`ReduceLROnPlateau` 无 `verbose` 参数（torch 2.12 已移除，仅 `--scheduler ReduceLROnPlateau` 可选用）。

## Gotchas

- `data/dataset.py` `ParquetDataConfig.bins` 用 `field(default_factory=...)` — 直接写 `list` 会在 3.12 报 mutable default。
- `logs/`、`*.parquet`、`*.pth` 不入库，`history` 在 `.opencode/memory/`（`.gitignore` 内 `.opencode/*` + `!.opencode/memory/`）。
- 全量单测真基线 **1356 项**（F=Failure，E=Error，S=Skipped）**0F/10E/40S**（2026-11-08 实测），**需 Temp 下 4 个证据目录就位**（缺则退化 1F/30E/40S，非引擎缺陷），见 `docs/agent/handoff-cnn-experiment-20261031.md` §5.1。10E 中 2 个为 `test_prefix_attestor`/`test_prefix_ledger_verifier` 的 pin 不符（**故意保留，禁止修绿**），其余归因 plotly 缺失 / Windows 文件锁 / `train.py` KeyError 'CNNTransformerConfig' / `RelativeScaler.identity_hash` / trainer / retail-config 滞后。legacy 守卫（`backtest.legacy.guard_legacy_disabled`）由 `test_engine_legacy_guard.py` 独立断言，跑全量即覆盖。
- `tests/unit/backtest/test_engine.py` 仅含模块文档字符串，发现 0 个用例；实际覆盖位于 `test_metrics_and_benchmark.py`、`test_cnn_adapter_rolling_semantics.py`、`test_cnn_adapter_target_semantics.py` 和 `test_cnn_adapter_regression.py`。
- 详规见 `docs/per_code_normalization_spec.md`（P/R/N/G 分组与 `ColumnRule` 决策表，正文含历史 G1~G9 说明）与项目记忆 `.opencode/memory/MEMORY.md`。
- 2026-10 的预测目标与树模型对照覆盖截面排序、RankIC 早停及历史策略收益，当前 F80 仍待同口径复测。[历史结论](docs/prediction_target_and_tree_2026.md)

## Archive

- `logs/KEEP/` 为保留目录，`logs/walkforward_d0/` 等为正常研究输出。显式执行轮转时会递归扫描 `run_*`，例如 `logs/walkforward_d0/F1/run_s42/` 可进入待删清单，`walkforward_d0/` 本身不会。`KEEP/` 子树和调用方通过 `exclude` 指定的当次目录受保护。2026-09-27 归档见 [日志编目](docs/archive/logs_manifest.csv)。[轮转规则](log_manager/AGENTS.md)
- 回测入口在 `backtest/cnn_adapter/`。CNN 从 `wheels/` 安装锁定的 `backtest-core`，相邻 `../backtest-core` 用于开发和构建。[版本对应与升级步骤](docs/ENGINE_MAP_2026.md#backtest-core-wheel)
- `scripts/frozen/*` 为冻结归档（自 `scripts/h10_rolling/*` + `scripts/wf_xgb_cs.py` 经 `git mv` 迁入，READ ONLY）：生产代码禁 import，复现命令见 `scripts/frozen/README.md`。
- `paper_jkx/` 2026-09-28 起源码入库（`logs/` 产物仍忽略），结论见 `docs/archive/paper_jkx_2024-2026_seven_routes.md`；主链路冻结A见 `docs/archive/main_2015-2026_prereg_A.md`。
- 2026 年 1–9 月（及 `B4060` 支线截至 `2026-12-18`）均已在探索期查看。正式前瞻验证需要 `2026-12-18` 之后未参与选参的新数据，目前暂无合格新数据。最新主基线及权重总表见 [b4060_robust_v2_baseline_20261227.md](docs/research/b4060_robust_v2_baseline_20261227.md)。[策略现状](README.md#策略现状)
