# 训练链路历史快照

> 基于 2026-09-01 01:24 的交付与冒烟记录，含后续口径注记。实际运行以 [AGENTS.md](AGENTS.md#commands) 为准。[输入维度](docs/per_code_normalization_spec.md#输入维度) · [F53 实验范围](docs/per_code_normalization_spec.md#f53-历史实验矩阵与适用范围) · [费用口径](docs/evidence_guide.md#数据交易费用与收益边界)

首次检出按[运行指南](AGENTS.md#首次检出)安装、跑最小门。§3.1 的 `train.py --smoke --num_workers 0` 仍是冒烟入口，需有可读的 Parquet，可用 `--parquet` 指定路径。其余示例按历史参数阅读，§4 的旧路径与资源估计对应当时环境。

本文中的 F 表示输入特征列数，F53 指 52 个原始特征与 1 个共享观测标记。G9 是早期两融特征组名。`UNIFIED_*` 是通用回测的固定费率常量，`target` 是排名带策略，`exp_ret` 是模型预测收益分数。

## 1. 数据与环境

### 1.1 [历史] 数据契约
- **当时的源文件**：`Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`，其他平台从 `data/test/train_data/` 读取同名文件。12,254,385 行 × 70 列，5199 股，2013-01-04 至 2026-08-31。
- **仓库内 `data/test/train_data/` 只有旧版** `train_data_v1_20130101-20251231_0faaf8c69c89.parquet`（11.4M × 58，~2025-12-31），F60 未复制入库（`.gitignore` 忽略 `*.parquet`）
- **Schema**：`code, kline_time, open/high/low/close/volume/amount/TOT_SHARE, is_trading`（10 基础列）+ 48 因子（`data/schema.py` `EXPORT_FACTORS`）+ 12 两融派生列（`margin_*_raw` / `margin_*_ts` / `short_*_raw` / `short_*_ts`）= 70 列
  - 52 个进入默认特征（`APPROVED_RAW_FEATURES`）；`return_*` 标签列、`pe/pb/pcf/ps` 估值、成长类列入 `PROHIBITED_COLUMNS`
   - 契约：`is_trading=False` 为合成行（OHLC/因子=NaN, volume/amount=0），训练侧必须过滤。
- **历史版本对比**：39 列 (2.9G) → 58 列 (+19 财务/两融) → 70 列 (+12 两融 raw/ts)，该快照文件指纹为 `26c3db036a26`。

### 1.2 [历史] uv 环境
- **量化环境**：`quant/pyproject.toml` / `requires-python >=3.12,<3.13` / `torch 2.13+cu126` / `AmazingData 1.1.8` + `tgw 1.0.8.7`
- **cnn 环境**：新建 `cnn/pyproject.toml` 复刻 quant 依赖并改为仓库内 wheel（`wheels/AmazingData-*.whl`、`wheels/tgw-*.whl`、`wheels/backtest_core-*.whl`），`uv sync --offline` 已通过
- **Python**：`cnn/.python-version = 3.12`，`uv run --project . python --version => 3.12.13`
- **验证**：`uv run --project . python -c "import torch, pyarrow, pandas"` 均可，`torch.cuda.is_available()=True`（实测 torch `2.12.0+cu130`）

## 2. 链路设计

### 2.1 [历史] NPZ 到 Parquet 的迁移
| 当时的旧链路 | 当时迁入的 Parquet 链路 |
|--------|--------|
| `processed_data_train/*.npz`（需手工多进程 `data_processor.py` 生成）| 单 parquet 直读（默认 `Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`） |
| 特征 8 维（历史 NPZ 实验）| Parquet 原始集合含 48 因子和 12 两融派生列。现行模型配置另见[输入维度](docs/per_code_normalization_spec.md#输入维度)。 |
| close-close 标签 | 迁移后的 open-open 标签：`open[t+1+horizon]/open[t+1]-1`，horizon=10 |
| `NPZSequentialDataset` 历史缓存块 | `ParquetDataset` 按 code 分组、滑动窗口、per-code 归一化 |

> 旧 NPZ 训练链路和 close-close 实验只用于历史追溯，不得与当前 parquet/open-open 结果混用。

### 2.2 历史链路与后补配置示例

本节含后续补充的 F80 和 rolling 示例。9 月 1 日冒烟的实际输入维度见 §3.2。
- **`data/dataset.py`**：
  - `ParquetDataConfig`：`seq_len=60, horizon=10, bins=51边界/52类（linspace(-0.38,0.38,51)）, normalize=relative（默认）, scaler_path=None`；另支持 `--normalize per_code`（E1，落盘 `logs/scaler_per_code.pkl`）与 `--normalize rolling`（E2–E5，`--rolling_scope e0..e5` 默认 `e5`）
  - `ParquetDataset`：读取 parquet → 过滤 `is_trading=False` → 按 code 排序 → 计算 open-open future return（`open[t+1+horizon]/open[t+1]-1`，horizon=10）→ relative 归一化 → 构建窗口索引
  - `create_dataloaders`：按时序切分。`per_code` 统计量只在训练侧拟合，验证侧复用。
  - 后补示例 `x [80,60]` 的列组合见[输入维度](docs/per_code_normalization_spec.md#输入维度)。
- **`train.py`**：交付的 Parquet 训练入口，接入 `Trainer`、`EMDLoss` 和 `LoggerManager`。
  - 记录中的切分：训练 `2013-01-01~2025-06-30`、验证 `2025-07-01~2025-12-31`、预留测试 `2026-01-01~`。
  - 后补模型示例：`CNNTransformer(featurenum=80, seq_len=60, num_classes=52, cnn_out_channels=128, d_model=256, nhead=8, layers=4)`。实际输入维度由数据集派生。
  - 训练：`AdamW(lr=3e-4, wd=1e-5)` + `EMDLoss(p=2, smooth)` + `CosineWarmup`（warmup 3 epoch → 余弦退火，`training/factory.py` `build_optimizer_scheduler`）

rolling 是 CNN 内的实验模式，不实现 quant exporter。`--rolling_scope e0..e5` 由 `data/rolling_scaler.py` `ROLLING_SCOPE_FEATURES`
派生：`e0=∅`、`e1/e2=P 组 18 列`、`e3=+volatility_5/10/20`、`e4=+volume_ratio_5/10/amihud`、`e5=+G9 *_raw 6`（滚动列数 0/18/18/21/24/30）；
入 scope 的 P 列 relative→252 滚动 robust，vol/volume/G 列 rolling winsor，非 scope 列按 `COLUMN_RULES`（R asinh / N clip01 / G fixed_clip）。
`close` 已解禁进 P 组（relative 分母 `close[t-1]`）。
**窗口历史补齐（context）**用切分日前的行构造窗口，标签日仍在验证区间内。**滚动统计量预热**决定观测不足时何时使用训练期回退统计量。两者的上限和适用模式见[实现映射](docs/per_code_normalization_spec.md#5-实现映射)。

### 2.3 兼容性修复（torch 2.12 + numpy 2.0 + py 3.12）
- `data/dataset.py` `ParquetDataConfig.bins` 改为 `field(default_factory=...)`（修复 mutable default 在 py3.12 的 ValueError）
- `training/early_stopping.py`: `np.Inf -> np.inf`（numpy 2.0 移除）
- `ReduceLROnPlateau(verbose=True)` 移除（torch 2.12 移除参数；现默认调度器为 `CosineWarmup`）

### 2.4 数据缓存（memmap）

- **位置**：`data/feature_cache.py`；缓存只落盘归一化**之后**的 `features`（float32）与小数组（标签/价格/时间），标签与价格保留真实精度。
- **开关**：`ParquetDataConfig.cache_enabled=False` 保冻结（单测/CI/评估脚本零改动）；`train.py` 训练入口默认开启，可用 `--no_cache` 关闭、`--rebuild_cache` 跳过命中并写新 generation。
- **缓存根解析优先级**：`--cache_dir` > 环境变量 `CNN_DATA_CACHE` > 平台默认。Linux：`$XDG_CACHE_HOME/cnn`（回退 `~/.cache/cnn`）；Windows：`%LOCALAPPDATA%\cnn\cache`（回退 `~/AppData/Local/cnn/cache`）。全程 `pathlib`，无盘符硬编码。
- **key 隔离维度**：parquet identity（路径/size/mtime/行数/schema digest）+ `role`（train/val）+ `mode`（relative/per_code/rolling）+ `rolling_scope`（e0..e5）+ `feature_cols`/`feature_cols_out` + scaler identity + `seq_len`/`horizon`/`max_windows_per_code`/`bins`，任一变化即不同 key，避免跨配置串缓存。
- **原子发布**：先在 `tmp-<pid>-<uuid>` 内顺序写数据 → `meta` → `.ok`，再 flush/close → `os.replace` 发布为新 generation 目录；读侧只认 `.ok`，未写完或异 key 一律 miss。重复写入递增 `-g<gen>`，**绝不覆盖在用目录**。
- **清理**：运行期不自动删除；清理只经显式模块级函数 `data.feature_cache.clear_cache(root, key)`。目录会随 generation 累积，需人工关注磁盘。
- **与 scaler 红线的关系**：缓存命中不改变归一化语义，也不削弱 `data/AGENTS.md` 的验证集红线——validation 命中仍须传入训练 scaler 并校验 identity/schema，缺 scaler 或 identity 不符照常报错，绝不重 fit。
- **验证命令**：
  ```bash
  uv run --project . python -m unittest tests.unit.data.test_feature_cache tests.unit.data.test_dataset_cache tests.unit.config.test_config_defaults
  uv run --project . python -m unittest discover tests/unit
  uv run --project . python -m data.dataset --max_codes 10 --normalize per_code
  # 指定 parquet（win32 共享盘示例路径）
  uv run --project . python -m data.dataset --parquet "Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet" --max_codes 10 --normalize per_code
  ```

## 3. 验证结果（冒烟）

### 3.1 [历史] 冒烟命令
```bash
uv run --project . python train.py --smoke --num_workers 0
# 等价于：--max_codes 20 --epochs 1 --batch_size 256（时序切分沿用默认 2013-01-01~2025-06-30 / 2025-07-01~2025-12-31）
```

### 3.2 日志
- **日志目录**：`logs/run_20260901_012401/`（含 `config.json`, `training.log`, `best_model.pth 15M`, `training_curve.png`, `confusion_matrix_*`）
- **数据集**：训练 49491 窗口 / 验证 8408 窗口（20股子集），该记录保留历史实验数字
- **模型**：该冒烟记录为历史 55 维输入实验；当前默认输入为 `[batch,80,60]`，`--no-cs_rank --no-mkt_factors` 时为 `[batch,53,60]`。模型返回接口见[模型契约](models/cnn_transformer/AGENTS.md)。
- **训练**：194 batch/epoch, ~27s/epoch, `Train Loss 0.0641 Acc 0.0820 Val Loss 0.0600 Acc 0.0985`，`best_model.pth` 已保存并可加载推理
- **曲线**：`training_curve.png` 已生成
- **历史标签分布**：当时记录的极端类别占比低于 0.1%。

### 3.3 推理校验
```bash
uv run --project . python -c "
import torch; from models.cnn_transformer.config import ModelConfig; from models.cnn_transformer.model import CNNTransformer
m=CNNTransformer(ModelConfig(featurenum=80, seq_len=60, num_classes=52, cnn_out_channels=128, d_model=256, nhead=8, cnn_kernel_sizes=[1,3,5,7,10], num_encoder_layers=4, dropout_rate=0.3))
m.eval()
print(m(torch.randn(2,80,60)).shape)  # => torch.Size([2,52])
"
```

### 3.4 后续口径注记：标签与回测时序

以下为接口与参数注记。§3.2 单独记录 2026-09-01 的冒烟指标。

- 窗口长度为 `T=60`，窗口末日为 T 日决策日。
- 标签收益为 `open[t+1+horizon]/open[t+1]-1`，默认 `horizon=10`，即 T+1 open 到 T+11 open。
- `BINS` 有 51 个边界（`linspace(-0.38,0.38,51)`，见 `config/defaults.py` `DEFAULT_BINS`），`np.digitize` 产生 `C=52` 类。
- 回测用 T 日收盘预测排序，次日开盘按规则执行。标签在 T+11 开盘结束，`target` 的持仓由排名退出等条件决定，实际账户收益按其成交与估值计算。[标签与回测边界](docs/per_code_normalization_spec.md#52-标签和回测边界)
- **回测费用模型**（adapter 唯一入口 `backtest/cnn_adapter/*`，`backtest/legacy.py` 为历史）：买入佣金 `max(买额×0.0002, 5 元)` + 过户费 `买额×0.00001`；卖出佣金 `max(卖额×0.0002, 5 元)` + 印花税 `卖额×0.0005`（单边）+ 过户费 `卖额×0.00001`。`--capital`（默认 100 万）用于折算最低 5 元佣金。旧 `--cost_rate` 已废弃（显式传入仅告警并忽略）。
- `scripts/frozen/*` 为冻结归档（自 `scripts/h10_rolling/*` + `scripts/wf_xgb_cs.py` 迁入，READ ONLY）：生产代码禁 import，复现命令见 `scripts/frozen/README.md`。
- **回测基准**：大盘指数 close-to-close（`--benchmark_index` 默认 `000300.SH` 沪深300，`--index_dir` 默认 `Z:/test/kline_index/day`）；超额 = 策略 annual − 指数 annual。旧「全截面等权」基准已弃用（`benchmark_nav` 仅测试保留）。
- **评估范围**：`--topn` 默认 `5 10 20`；target 模式默认 `sell_buffer=500`，可选 `--exit-on-nonpositive`（预测 exp_ret ≤ 0 即卖）。`metrics.json`/打印输出 `avg_cash_ratio`（rolling 恒 0；target 实测）。
- **target 强买门槛**：`--strong_buy_threshold F`（target 模式）为**绝对预测收益强买门槛**，仅当买入带（`rank <= target_size`）候选 `exp_ret >= F` 才买入；不满足者跳过该槽、**留现金、不补位**。默认 `0.0` = 关闭该规则（行为与不启用前逐位一致），负值由引擎 `raise ValueError`。执行顺序 `strong_buy → 涨停检查`。
- 训练 scaler fit 后保存为 `logs/scaler_per_code.pkl`（仅 `per_code` 模式；默认 `relative` 无 scaler/state），验证集复用该文件，禁止在验证集重新 fit。

## 4. [历史] 运行命令

命令和资源估计对应快照。实际运行见 [AGENTS.md](AGENTS.md#commands)。

### 4.1 小样本调试
```bash
uv run --project . python train.py --max_codes 100 --epochs 5 --batch_size 512 --num_workers 4
```

### 4.2 全量训练（5199 股，约 10M 窗口，需 ~8G 内存 + 5G 显存，单 epoch 约 20-30 分钟）
```bash
uv run --project . python train.py --epochs 50 --batch_size 256 --num_workers 4
# 或自定义时序切分
uv run --project . python train.py --train_start 2013-01-01 --train_end 2025-06-30 --val_start 2025-07-01 --val_end 2025-12-31 --epochs 50
```

### 4.3 仅训练集（无验证集，快速吞吐）
```bash
uv run --project . python train.py --no_val --epochs 10
```

### 4.4 数据集单独测试
```bash
uv run --project . python -m data.dataset --max_codes 20
uv run --project . python -m data.dataset --max_codes 100  # 更大数据
```

## 5. [历史] 文件清单

```
cnn/
  pyproject.toml  # 新增，与 quant 同构
  .python-version # 3.12
  data/
    test/train_data/train_data_v1_*.parquet  # 仓库内为旧版 0faaf8c69c89（约 3.5G）；F60 默认路径在 Z:/test/train_data/
    dataset.py  # 新增，核心数据集（默认 `normalize=relative`，horizon=10）
  train.py  # 新增，直通训练入口
  training/early_stopping.py  # 修复 np.inf
  logs/
    scaler_per_code.pkl  # per-code 统计（仅 per_code 模式：训练集拟合，验证集复用；relative 默认无此文件）
    run_20260901_012401/  # 冒烟产物（历史）
  README_TRAINING_CHAIN.md  # 本文件
```
