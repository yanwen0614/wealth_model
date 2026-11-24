# 脚本索引

> 历史快照声明：本文档部分口径（`F45/horizon=5` 等）已过时，仅作历史记录。
> 当前权威以 `AGENTS.md` + `data/schema.py` 为准。

当前共同契约：训练数据来自 parquet，先过滤 `is_trading=False`；默认 `relative` 输出 `F=80`
（52 raw feature `P18+R16+N12+G6` + 1 共享 `g9_observed_mask` + 16 `cs_*` + 11 `mkt_*`；`--no-cs_rank --no-mkt_factors` 回落 `F=53`）。`48` 是 `EXPORT_FACTORS` 原始因子集合，`F=45`（39+6 mask）/`F=55` 为历史 schema。
序列长度 `T=60`，horizon=10，标签为 `open[t+1+horizon]/open[t+1]-1`；51 个 BINS 边界对应
`C=52`。`per_code` 模式 scaler 由训练集 fit 并保存为 `logs/scaler_per_code.pkl`，验证集复用该统计（`relative` 无 scaler）。

| 脚本 | 用途 |
|------|------|
| `train.py` | 唯一训练入口 |
| `multi_seed_train.py` | 多 seed 串行训练 + λ 波动 + 汇总 |
| `eval_bins_mapping.py` | 52→11 类映射评估 |
| `build_ohlc_path.py` | 构建回测用 open 路径表 |
| `recompute_bins.py` | 全量 bins 分位离线重算 |
| `plot_topn_curve.py` | TopN 收益折线图（多模型对比） |
| `run_backtest.py` | 逐日回测 CLI |
| `run_eval_pipeline.py` | scaler → 推理缓存 → OHLC 路径表 —步到位 |
| `run_eval_full.sh` | shell 一键：推理 → rolling 回测 → TopN 曲线 |

---

## `train.py` — 训练入口

```
uv run --project . python train.py [选项]
```

| 选项 | 默认 | 说明 |
|------|------|------|
| `--smoke` | off | 冒烟：`max_codes=20, epochs=1` |
| `--max_codes N` | 全量 | 限 N 只股票（调试用） |
| `--epochs N` | 50 | 训练轮数 |
| `--batch_size N` | 256 | batch size |
| `--lr LR` | 3e-4 | 学习率 |
| `--patience N` | 10 | 早停耐心轮数 |
| `--scheduler NAME` | `CosineWarmup` | LR 调度器（可选 `CosineAnnealingWarmRestarts` / `ReduceLROnPlateau`） |
| `--normalize MODE` | `relative` | 归一化模式（`relative` / `per_code` / `rolling`） |
| `--no-cs_rank` / `--no-mkt_factors` | 两组特征开启 | 同时关闭后 `F` 从 80 回落到 53 |
| `--featurenum N` | 实测派生 | 显式≠实测值直接 raise |
| `--num_workers N` | 4 | DataLoader worker 数 |
| `--seq_len N` | 60 | 序列长度 |
| `--horizon N` | 10 | 预测 horizon（日） |
| `--dual_head` | off | 双头回归 `EMD + λ·Huber` |
| `--pure_reg` | off | 纯回归消融（仅 Huber） |
| `--lambda_reg λ` | 0.2 | 回归损失权重 |
| `--huber_delta δ` | 1.0 | Huber delta |
| `--train_start / --train_end` | 2013-01-01 / 2025-06-30 | 训练时间范围 |
| `--val_start / --val_end` | 2025-07-01 / 2025-12-31 | 验证时间范围 |
| `--no_val` | off | 跳过验证集 |

示例：

```
# 冒烟测试（20 股 1 epoch，快速验证链路通断）
uv run --project . python train.py --smoke --num_workers 0

# 全量双头训练
uv run --project . python train.py --dual_head --lambda_reg 0.2 --epochs 50 --batch_size 256
```

---

## `scripts/multi_seed_train.py` — 多 seed 训练

```
uv run --project . python -m scripts.multi_seed_train [选项]
```

继承 `train.py` 全部数据/模型参数，额外：

| 选项 | 默认 | 说明 |
|------|------|------|
| `--seeds S` | `42,123,2024` | 逗号分隔的 seed 列表 |
| `--lambda_reg λ` | 0.2 | 回归权重基准值 |
| `--lambda_jitter δ` | 0.005 | λ 随机波动范围（±δ） |

每个 seed 的 λ = `lambda_reg + uniform(-jitter, +jitter)`，seed 内固定。完成后输出汇总 CSV 到 `logs/multi_seed_summary_*.csv`。

示例：

```
# 冒烟：2 seed，1 epoch
uv run --project . python -m scripts.multi_seed_train --smoke --seeds 42,123 --num_workers 0

# 全量：3 seed，50 epoch
uv run --project . python -m scripts.multi_seed_train --seeds 42,123,2024 --epochs 50 --dual_head

# 自定义 λ 基准和波动范围
uv run --project . python -m scripts.multi_seed_train --smoke --seeds 42,123 --lambda_reg 0.6 --lambda_jitter 0.01
```

---

## `scripts/eval_bins_mapping.py` — 52→11 类映射评估

```
uv run --project . python scripts/eval_bins_mapping.py [选项]
```

从训练好的 52 类模型做 softmax → 期望收益 → digitize 到 11 bins，评估 RankIC / 分位命中 / Top10%。

| 选项 | 默认 | 说明 |
|------|------|------|
| `--max_codes N` | 全量 | 限 N 只股票 |
| `--checkpoint PATH` | 自动找 | 指定 `best_model.pth` |
| `--preds_cache PATH` | 无 | 缓存推理结果 npz（供回测用） |

---

## `scripts/build_ohlc_path.py` — 构建回测路径表

```
uv run --project . python scripts/build_ohlc_path.py [选项]
```

生成 (code, 标签日) → 买入价 / 卖出价 / 持仓天数的 npz 表。**当前 adapter 回测直读 parquet 真实 OHLC，本表仅历史兼容**（`CnnMarketDataProvider(ohlc_path=...)` 传入即 DeprecationWarning）。

| 选项 | 默认 | 说明 |
|------|------|------|
| `--val_start / --val_end` | 2025-07-01 / 2025-12-31 | 时间范围 |
| `--full` | off | 全量输出（含训练期） |
| `--out PATH` | 自动 | 输出 npz 路径 |

---

## `scripts/recompute_bins.py` — 全量 bins 分位重算

```
uv run --project . python scripts/recompute_bins.py [选项]
```

离线重算训练集 future_ret 的分位数 bins（不含验证集，防未来泄露）。

| 选项 | 默认 | 说明 |
|------|------|------|
| `--output PATH` | 控制台 | 输出 bins 到文件 |
| `--strategy` | 默认 | 分位策略（等宽/等频/自定义） |

> 口径注意：历史版本曾按 close-close 计算；该旧结果不可与当前 open-open 训练、评估或回测混用。
> 当前口径应使用 `open[t+1+horizon]/open[t+1]-1`（默认 horizon=10），并保留 51 个 BINS 边界。

---

## `scripts/plot_topn_curve.py` — TopN 收益折线图

```
uv run --project . python scripts/plot_topn_curve.py \
  --preds logs/preds_a.npz logs/preds_b.npz \
  --labels base dual --out logs/topn.png
```

从 `eval_bins_mapping.py` 缓存的 preds npz 读逐样本预测，按交易日截面统计各 TopN 档的真实收益均值，绘制折线图，支持多模型对比。

---

## `scripts/run_backtest.py` — 逐日回测

回测时序固定为 T 日决策、T+1 open 买入、T+1+horizon open 卖出（默认 horizon=10，即 T+11 open）。输入预测缓存与 `--parquet` 必须
来自同一 open-open 口径；旧 close-close 缓存不可混用。

> `--parquet` 应指向产出该 preds 的同一份数据。当前权威为 PIT 版
> `Z:/dev/train_data_pit/train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet`；
> 复现旧缓存时须改用其对应的旧 F60（`..._20260831_26c3db036a26`，财务列含前视偏差，不得用于验收）。

```
uv run --project . python scripts/run_backtest.py \
  --preds logs/preds_a.npz logs/preds_b.npz \
  --parquet "Z:/dev/train_data_pit/train_data_v1_F60-0f3a9834_20130101-20260930_e4b4814f0786.parquet" \
  --index_dir Z:/prd/kline_index/day --topn 10 --out_dir logs/bt_check
```

| 选项 | 说明 |
|------|------|
| `--preds` | 一个或多个 preds npz |
| `--ohlc` | **已废弃**：adapter 直读 `--parquet` 真实 OHLC，显式传入仅告警并忽略 |
| `--mode` | `rolling`（默认 TopN 固定持有）或 `target`（目标持仓数） |
| `--target_size N` | target 模式下的目标持仓数 |
| `--sell_buffer N` | target 模式的缓冲池大小（默认 500） |
| `--exit-on-nonpositive` | target 模式：持仓预测 `<= exit_threshold` 即卖出（忽略缓冲池） |
| `--exit_threshold F` | `--exit-on-nonpositive` 的预测阈值（默认 0.0） |
| `--strong_buy_threshold F` | target 模式：绝对预测收益强买门槛，买入带内候选 `exp_ret >= F` 才买入，不满足者跳过留现金不补位（默认 0.0 = 关闭；负值报错；先 `strong_buy` 后涨停检查） |
| `--capital F` | 组合本金（元），用于最低佣金折算（默认 1,000,000） |
| `--buy_rate F` / `--sell_rate F` | 买/卖佣金费率（默认 0.0002） |
| `--stamp_rate F` | 卖出印花税费率（默认 0.0005，单边） |
| `--min_commission F` | 单笔最低佣金（元，默认 5.0） |
| `--topn N...` | rolling 模式各档位持仓数（默认 `5 10 20`） |
| `--index_dir DIR` | 大盘指数日线 parquet 目录（默认 win32 `Z:/test/kline_index/day`；该路径实测不存在，当前可用 `Z:/prd/kline_index/day`） |
| `--benchmark_index CODE` | 基准指数代码（默认 `000300.SH` 沪深300） |
| `--transfer_rate F` | 过户费费率（默认 0.00001，双边） |
| `--cost_rate F` | **已废弃**：显式传入仅告警并忽略 |

费用为逐笔 A 股模型（常量见 `backtest/cnn_adapter/common.py` `UNIFIED_*`）：买入
`max(成交额×buy_rate, min_commission) + 成交额×transfer_rate`；卖出
`max(成交额×sell_rate, min_commission) + 成交额×stamp_rate + 成交额×transfer_rate`。

基准为大盘指数 close-to-close 涨跌幅（不收费率），超额 = 策略 annual − 指数 annual；
指数文件缺失显式报错，区间无数据则告警并跳过基准。输出：`metrics.json`（含 benchmark、
各模型各档位指标与 `avg_cash_ratio`）、持仓 CSV、净值 PNG。

---

## 冻结归档（`scripts/frozen/`，READ ONLY）

`h10_rolling/*`（7 文件）+ `wf_xgb_cs.py` 已 `git mv` 迁入 `scripts/frozen/`（历史保留可查），
生产代码禁 import。复现命令与冻结声明见 `scripts/frozen/README.md`。
