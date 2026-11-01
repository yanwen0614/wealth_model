# 训练链路说明（parquet -> per-code -> CNN）

> 历史快照声明：本文档为 2026-09-01 交付快照，部分口径（旧切分/旧维度）已过时。
> 当前权威以 `AGENTS.md` + `data/schema.py` 为准。

> 交付时间：2026-09-01 01:24（冒烟训练已跑通）

## 1. 数据与环境

### 1.1 当前数据契约
- **源文件**：`Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`（win32 默认，见 `config/defaults.py` `DEFAULT_PARQUET`；非 win32 回落到相对路径 `data/test/train_data/同名文件`）—— **12,254,385 行 × 70 列, 5199 股**，时间范围 2013-01-04 ~ 2026-08-31
- **仓库内 `data/test/train_data/` 只有旧版** `train_data_v1_20130101-20251231_0faaf8c69c89.parquet`（11.4M × 58，~2025-12-31），F60 未复制入库（`.gitignore` 忽略 `*.parquet`）
- **Schema**：`code, kline_time, open/high/low/close/volume/amount/TOT_SHARE, is_trading`（10 基础列）+ 48 因子（`data/schema.py` `EXPORT_FACTORS`）+ 12 两融派生列（`margin_*_raw` / `margin_*_ts` / `short_*_raw` / `short_*_ts`）= 70 列
  - 52 个进入默认特征（`APPROVED_RAW_FEATURES`）；`return_*` 标签列、`pe/pb/pcf/ps` 估值、成长类列入 `PROHIBITED_COLUMNS`
   - 契约：`is_trading=False` 为合成行（OHLC/因子=NaN, volume/amount=0），训练侧必须过滤。
- **历史版本对比**：旧 39 列 (2.9G) → 58 列 (+19 财务/两融) → 70 列 (+12 两融 raw/ts)，当前默认指纹 `26c3db036a26`

### 1.2 同构 uv 环境
- **量化环境**：`quant/pyproject.toml` / `requires-python >=3.12,<3.13` / `torch 2.13+cu126` / `AmazingData 1.1.8` + `tgw 1.0.8.7`
- **cnn 环境**：新建 `cnn/pyproject.toml` 复刻 quant 依赖并改为仓库内 wheel（`wheels/AmazingData-*.whl`、`wheels/tgw-*.whl`、`wheels/backtest_core-*.whl`），`uv sync --offline` 已通过
- **Python**：`cnn/.python-version = 3.12`，`uv run --project . python --version => 3.12.13`
- **验证**：`uv run --project . python -c "import torch, pyarrow, pandas"` 均可，`torch.cuda.is_available()=True`（实测 torch `2.12.0+cu130`）

## 2. 链路设计

### 2.1 历史链路与当前链路
| 旧链路 | 新链路 |
|--------|--------|
| `processed_data_train/*.npz`（需手工多进程 `data_processor.py` 生成）| 单 parquet 直读（默认 `Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet`） |
| 特征 8 维（历史 NPZ 实验）| parquet 原始集合含 48 因子 + 12 两融派生列；当前默认输出 `F=80`（52 raw feature `P18+R16+N12+G6` + 1 共享 `g9_observed_mask` + 16 `cs_*` + 11 `mkt_*`），`--no-cs_rank --no-mkt-factors` 回落到 `F=53`；历史 `F=69`（51+18 mask）、`F=45`（39+6 mask）、`F=55` 为旧 schema |
| 历史 close-close 标签 | 当前 open-open：`open[t+1+horizon]/open[t+1]-1`，horizon=10 |
| `NPZSequentialDataset` 历史缓存块 | `ParquetDataset` 按 code 分组、滑动窗口、per-code 归一化 |

> 旧 NPZ 训练链路和 close-close 实验只用于历史追溯，不得与当前 parquet/open-open 结果混用。

### 2.2 核心模块
- **`data/dataset.py`**：
  - `ParquetDataConfig`：`seq_len=60, horizon=10, bins=51边界/52类（linspace(-0.38,0.38,51)）, normalize=relative（默认）, scaler_path=None`；另支持 `--normalize per_code`（E1，落盘 `logs/scaler_per_code.pkl`）与 `--normalize rolling`（E2–E5，`--rolling_scope e0..e5` 默认 `e5`）
  - `ParquetDataset`：读取 parquet → 过滤 `is_trading=False` → 按 code 排序 → 计算 open-open future return（`open[t+1+horizon]/open[t+1]-1`，horizon=10）→ relative 归一化 → 构建窗口索引
  - `create_dataloaders`：仅训练集 fit scaler 并落盘，验证集复用 `logs/scaler_per_code.pkl`（防泄露），支持时序切分
  - 默认输出：`x [80,60]`，52 个 raw feature（`P→R→N→G` 顺序）+ 1 个共享 `g9_observed_mask` + 16 `cs_*` + 11 `mkt_*`；`--no-cs_rank --no-mkt-factors` 回落 `x [53,60]`。原始 48 因子集合不等于模型输入维度，`close` 已解禁进 P 组（relative 分母 `close[t-1]`）
- **`train.py`**：新训练入口，兼容 `Trainer` / `EMDLoss` / `LoggerManager`
  - 时序切分默认：训练 `2013-01-01~2025-06-30` / 验证 `2025-07-01~2025-12-31` / 测试 `2026-01-01~`（见 `config/defaults.py` `_BASE_CONFIG`）
  - 模型默认：`CNNTransformer(featurenum=80, seq_len=60, num_classes=52, cnn_out_channels=128, d_model=256, nhead=8, layers=4)`；`featurenum` 以 `ParquetDataset.num_features=len(feature_cols_out)` 实测派生为权威
  - 训练：`AdamW(lr=3e-4, wd=1e-5)` + `EMDLoss(p=2, smooth)` + `CosineWarmup`（warmup 3 epoch → 余弦退火，`training/factory.py` `build_optimizer_scheduler`）

rolling 是 CNN 内的实验模式，不实现 quant exporter。`--rolling_scope e0..e5` 由 `data/rolling_scaler.py` `ROLLING_SCOPE_FEATURES`
派生：`e0=∅`、`e1/e2=P 组 18 列`、`e3=+volatility_5/10/20`、`e4=+volume_ratio_5/10/amihud`、`e5=+G9 *_raw 6`（滚动列数 0/18/18/21/24/30）；
入 scope 的 P 列 relative→252 滚动 robust，vol/volume/G 列 rolling winsor，非 scope 列按 `COLUMN_RULES`（R asinh / N clip01 / G fixed_clip）。
`close` 已解禁进 P 组（relative 分母 `close[t-1]`）。
validation 可使用 split 前最多 251 个有效交易日 context（frozen/relative 场景上限为 `seq_len-1`）；context 先经同一训练 scaler 变换，
**可进入滑动窗口作 warmup 输入，但绝不作为标签日、不产生样本标签**，标签日覆盖 = 区间交易日数 − `(horizon+1)`；
frozen/relative 与 rolling 的 state/schema/checkpoint identity 隔离。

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

### 3.1 命令
```bash
uv run --project . python train.py --smoke --num_workers 0
# 等价于：--max_codes 20 --epochs 1 --batch_size 256（时序切分沿用默认 2013-01-01~2025-06-30 / 2025-07-01~2025-12-31）
```

### 3.2 日志
- **日志目录**：`logs/run_20260901_012401/`（含 `config.json`, `training.log`, `best_model.pth 15M`, `training_curve.png`, `confusion_matrix_*`）
- **数据集**：训练 49491 窗口 / 验证 8408 窗口（20股子集），该记录保留历史实验数字
- **模型**：该冒烟记录为历史 55 维输入实验；当前默认输入为 `[batch,80,60]` → 52 logits（`--no-cs_rank --no-mkt-factors` 时为 `[batch,53,60]`）
- **训练**：194 batch/epoch, ~27s/epoch, `Train Loss 0.0641 Acc 0.0820 Val Loss 0.0600 Acc 0.0985`，`best_model.pth` 已保存并可加载推理
- **曲线**：`training_curve.png` 已生成

### 3.3 推理校验
```bash
uv run --project . python -c "
import torch; from models.cnn_transformer.config import ModelConfig; from models.cnn_transformer.model import CNNTransformer
m=CNNTransformer(ModelConfig(featurenum=80, seq_len=60, num_classes=52, cnn_out_channels=128, d_model=256, nhead=8, cnn_kernel_sizes=[1,3,5,7,10], num_encoder_layers=4, dropout_rate=0.3))
m.eval()
print(m(torch.randn(2,80,60)).shape)  # => torch.Size([2,52])
"
```

### 3.4 标签与回测时序

- 窗口长度为 `T=60`，窗口末日为 T 日决策日。
- 标签收益为 `open[t+1+horizon]/open[t+1]-1`，默认 `horizon=10`，即 T+1 open 到 T+11 open。
- `BINS` 有 51 个边界（`linspace(-0.38,0.38,51)`，见 `config/defaults.py` `DEFAULT_BINS`），`np.digitize` 产生 `C=52` 类。
- 回测使用 T 日预测排序，T+1 open 买入，T+11 open 卖出；标签收益和持仓收益必须保持同一 open-open 口径（horizon=10）。
- **回测费用模型**（adapter 唯一入口 `backtest/cnn_adapter/*`，`backtest/legacy.py` 为历史）：买入佣金 `max(买额×0.0002, 5 元)` + 过户费 `买额×0.00001`；卖出佣金 `max(卖额×0.0002, 5 元)` + 印花税 `卖额×0.0005`（单边）+ 过户费 `卖额×0.00001`。`--capital`（默认 100 万）用于折算最低 5 元佣金。旧 `--cost_rate` 已废弃（显式传入仅告警并忽略）。
- `scripts/frozen/*` 为冻结归档（自 `scripts/h10_rolling/*` + `scripts/wf_xgb_cs.py` 迁入，READ ONLY）：生产代码禁 import，复现命令见 `scripts/frozen/README.md`。
- **回测基准**：大盘指数 close-to-close（`--benchmark_index` 默认 `000300.SH` 沪深300，`--index_dir` 默认 `Z:/test/kline_index/day`）；超额 = 策略 annual − 指数 annual。旧「全截面等权」基准已弃用（`benchmark_nav` 仅测试保留）。
- **评估范围**：`--topn` 默认 `5 10 20`；target 模式默认 `sell_buffer=500`，可选 `--exit-on-nonpositive`（预测 exp_ret ≤ 0 即卖）。`metrics.json`/打印输出 `avg_cash_ratio`（rolling 恒 0；target 实测）。
- **target 强买门槛**：`--strong_buy_threshold F`（target 模式）为**绝对预测收益强买门槛**，仅当买入带（`rank <= target_size`）候选 `exp_ret >= F` 才买入；不满足者跳过该槽、**留现金、不补位**。默认 `0.0` = 关闭该规则（行为与不启用前逐位一致），负值由引擎 `raise ValueError`。执行顺序 `strong_buy → 涨停检查`。
- 训练 scaler fit 后保存为 `logs/scaler_per_code.pkl`（仅 `per_code` 模式；默认 `relative` 无 scaler/state），验证集复用该文件，禁止在验证集重新 fit。

## 4. 如何运行全量训练

### 4.1 小样本调试（推荐先跑）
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

## 5. 文件清单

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

## 6. 后续建议
- **全量压测**：明日可跑 `max_codes 500` 进一步验证内存与速度，再切全量
- **特征选择**：48 是 `EXPORT_FACTORS` 原始因子集合；当前默认输出 `F=80`（52 raw feature `P18+R16+N12+G6` + 1 共享 `g9_observed_mask` + 16 `cs_*` + 11 `mkt_*`），`--no-cs_rank --no-mkt-factors` 回落 `F=53`；历史 `F=69`（51+18 mask）、`F=45`（39+6 mask）、`F=55` 仅用于旧记录，显式特征选择需单独记录维度
- **标签 horizon**：默认 10 日（`config/defaults.py` `_BASE_CONFIG` `HORIZON=10`），可尝试 20 日对比（旧 5 日记录均为历史）
- **不平衡**：当前 52 类极不均衡（头部类占 <0.1%），可考虑 `class_weights` 或 `HalfClassWeightedCrossEntropy`
- **scaler 复用**：`per_code` 模式训练集 fit 后保存 `logs/scaler_per_code.pkl`，验证/推理侧务必复用同一文件（默认 `relative` 无 scaler）
```
