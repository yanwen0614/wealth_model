# CNN 训练项目

> 口径声明：本文档契约以 `AGENTS.md` + `data/schema.py` 为权威（`F80/H10/relative/adapter`）；历史数值（旧 `F53`/`F69`/`horizon=5` 等）仅在标注处作历史记录。

本项目以 parquet 为训练数据主入口，唯一训练入口是 `train.py`。

当前默认契约（与 `config/defaults.py` + `data/schema.py` + `data/scaler.py` 一致）：

- 读取 parquet（默认 `train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`，12.25M 行 × 70 列 / 5199 股），并过滤 `is_trading=False` 的合成行。
- 默认 **relative 归一化**（`NORMALIZE=relative`，`RelativeScaler` 无状态/无 fit；`per_code`/`rolling` 需显式 `--normalize` opt-in，rolling 默认 scope `e5`）。
- 默认模型输入为 `F=80`：52 个 raw feature（`P18+R16+N12+G6`，列序 `P→R→N→G`）+ 1 个共享 `g9_observed_mask` + 16 个 `cs_*` 截面 rank 列 + 11 个 `mkt_*` 市场因子列；`close` 已解禁进 P 组（relative 分母 `close[t-1]`）。`--no-cs_rank --no-mkt-factors` 回到 `F=53`（52+1 mask）。历史 schema：`F=69`（51 raw + 18 逐列 mask，或 52+1+16 cs）、`F=45`（39+6 mask）、`F=55`。
- 序列长度 `T=60`，预测 horizon=10；标签收益为 `open[t+1+horizon]/open[t+1]-1`（即 T+1 open 到 T+11 open）。
- `BINS` 含 51 个边界（`linspace(-0.38,0.38,51)`），对应 `C=52` 个类别。
- 时序切分默认：训练 `2013-01-01~2025-06-30` / 验证 `2025-07-01~2025-12-31` / 测试 `2026-01-01~`。
- scaler 只在训练集 fit（`per_code` 模式落盘 `logs/scaler_per_code.pkl`，验证集复用；`relative` 默认无 scaler/state）。
- 回测唯一入口 `backtest/cnn_adapter/*`（`backtest/legacy.py` 为历史）；回测按 T 日决策、T+1 open 买入、T+11 open 卖出；费用=买佣万2（最低5元）/卖佣万2（最低5元）+ 印花税万5（卖出单边）+ 过户费万1（双边），常量见 `backtest/cnn_adapter/common.py` `UNIFIED_*`；基准=大盘指数（默认沪深300 `000300.SH`）。
- `scripts/frozen/*` 为冻结归档（自 `scripts/h10_rolling/*` + `scripts/wf_xgb_cs.py` 迁入，READ ONLY）：生产代码禁 import，复现命令见 `scripts/frozen/README.md`。

运行、数据处理和归一化细节见 [README_TRAINING_CHAIN.md](README_TRAINING_CHAIN.md) 与
[per-code 归一化规范](docs/per_code_normalization_spec.md)。
