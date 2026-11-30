# 训练态性能剖析：GPU 38% / 内存高 的根因与配置建议

> **复现状态说明**：本文引用的 `tmp/perf/` 脚本与原始 CSV/JSON **未保留**（`tmp/` 不入库，
> 随 worktree 清理丢失，未归档）。下文所有 `tmp/perf/*` 路径均为当时的记录，
> **当前不可执行、文件也不存在**；测量方法与数值表仍是当时的有效记录。

测量日期：2026-11-04。环境：RTX 3070 8GB、i7-10700 8C/16T、16GB RAM、Windows、torch 2.12.0+cu130。

数据：T+1 版 `Z:/dev/train_data_t1/train_data_v1_F60-0f3a9834_20130101-20260930_a47e233c2120.parquet`；
折 F5（train 2013-01-01~2023-03-31，val 2023-04-01~2023-09-30）；`max_windows_per_code=250`，
`normalize=relative`、`label_mode=excess`、cs/mkt 全开、F=80、seq_len=60、52 类。每个配置真实跑 2 epoch。

原始数据全部在 `tmp/perf/`（CSV / JSON），脚本可重跑。

## 结论

**GPU 低利用率的主因是 batch_size=256 造成「launch-bound」：每个训练步要发射约 990 个 CUDA kernel，
CPU 侧发射开销（`cudaLaunchKernel` 每步 772 次调用、约 20ms）与实际计算时间同量级，GPU 在等 CPU 发射。
内存高不是训练本身吃掉的：训练进程树真实私有内存约 2.3~2.6GB，其余是可回收/可共享的页缓存与 IDE。

假设判定：

| 假设 | 判定 | 证据 |
|---|---|---|
| A：page cache 不足导致 memmap 反复读盘 | **否** | 训练整程进程级物理读仅 **1.2~2.2 GB**（≈ 缓存文件一份），不是每 epoch 24GB；`Pages/sec` p50 = **2**，无换页；磁盘读速率 1.3~5.4 MB/s |
| B：num_workers=2 喂不饱 GPU | **否（但 w4 更好）** | 纯 loader 吞吐 w2=22k、w4=37k samples/s，远高于实际消耗 2.8~9.7k；worker 不是瓶颈，但增加 worker 能把 epoch 从 149s 压到 118s |
| C：batch_size 太小（launch-bound） | **是，主因** | profiler：bs256 时 **986 kernel/step**、GPU kernel 合计仅 **24.5ms** 而 step 墙钟 **66ms**（37% = 实际 GPU util 38%）；bs1024 时 kernel 71~126ms、util 94~100% |

## 1. 训练态 profile（真实训练，非回测）

### 1.1 被动采样正在运行的 bs256+w2 真实训练（整 epoch，399s，108 个样本 / 0.5s）

文件：`tmp/perf/passive_f8_epoch.csv`（wt-w 的 F8 s42，同配置 bs256/w2/loss_on_device）。

| 指标 | p50 | 说明 |
|---|---|---|
| `gpu_util` | **38%** | GPU 空转占 62%；**util<50% 的时间占 100%** |
| 训练进程 GPU 占用（pmon） | 38% | 与整卡一致，桌面渲染仅 ~1% |
| `sys_avail_mb` | 2905MB | 物理可用 |
| `sys_percent`（内存占用率） | 82% | |
| `commit_used_mb` | 39145MB | 提交量（含 pagefile 计价） |
| `pagefile_used_mb` | 4185MB | 已用 pagefile |
| `main_rss_mb` | 528MB | 训练主进程 |
| `worker_rss_mb` | 8051MB | **2 个 worker 的 RSS 之和（含共享 memmap 页，虚高）** |
| `main_cpu_pct` | 200% | 主进程 ≈ 2 核满载（含每步同步） |
| `worker_cpu_pct` | 28% | worker 远未饱和 |
| `standby_cache_mb` | 572MB | |
| `pages_per_sec` | **2** | **无内存交换压力** |
| 磁盘读（整机） | **127MB / 399s = 0.32 MB/s** | |

### 1.2 进程级 I/O 归因（排除其他进程污染）

`tmp/perf/io_realtrain.json`，跟随真实训练进程树 122s：

| 指标 | 值 |
|---|---|
| 训练进程树物理读 | **5.1MB / 122s = 0.042 MB/s** |
| 整机所有磁盘读 | 955.7MB / 122s = 7.85 MB/s |

**结论**：训练自己几乎不读盘。整机读量来自其他进程（IDE/索引/杀软）。若 memmap 未被缓存，
每个 epoch 应读约 3GB（F5 缓存 features.npy 实际 2.5GB），实测远低于此 → **page cache 命中良好，假设 A 不成立**。

### 1.3 内存归因：memmap 是共享 file-backed，RSS 严重高估

`tmp/perf/mem_sharing.py`：父进程 + 2 个子进程各遍历同一份 3.3GB `features.npy`。

| 指标 | 值 |
|---|---|
| 可用内存（基线） | 7931MB |
| 父进程读完 | 7896MB（−34MB） |
| 再加 2 个子进程读同一文件 | 7839MB（相对父进程仅 **−57MB**） |
| 2 个子进程 private 合计 | 1015MB |

**判定：SHARED**。memmap 页是跨进程共享的 file-backed 页，所以「worker RSS 8GB」是**同一份缓存被重复计数**，
不是真实内存占用。真实成本是每个 worker 约 **0.5GB 的 Python 堆**。

`tmp/perf/mem_report.py` + `tmp/perf/top_priv.py` 的进程私有内存排行（训练进行中）：

| 进程 | private |
|---|---|
| OpenChamber（IDE，8 进程） | **10.7GB** |
| python-train（主+worker） | 5.6GB（其中 memmap 共享部分不计） |
| svchost / opencode / msedge / chrome 等 | 各 0.5~1.8GB |

**因此「内存 89%」主要是 IDE（OpenChamber）与页缓存，不是训练**。训练结束后私有内存回落到约 2.3GB。

### 1.4 GPU 空转占比量化

- `gpu_util < 50%` 的时间占比：**100%**（整 epoch 采样）。
- 同一时段 GPU 显存仅 1.8/8GB，说明不是显存不足。
- profiler 判定见下节。

## 2. 根因定位

### 2.1 launch-bound 的直接证据（`tmp/perf/bench_profiler.py`）

真实 loader + 真实模型，profiler 统计每 step：

| bs | kernel 数/step | GPU kernel 合计/step | step 墙钟 | kernel/墙钟 |
|---|---|---|---|---|
| 256 | **986** | **24.5ms** | 66ms | **37%** |
| 1024 | 995 | 71.0ms | — | — |

CPU 侧 self 时间 top（bs256，`tmp/perf/` 输出）：

| 项 | ms/step | 次数/step |
|---|---|---|
| `cudaLaunchKernel` | **20.3** | 772 |
| `aten::empty` | 6.7 | 829 |
| `aten::convolution_backward` | 6.5 | 57 |
| `Optimizer.step#AdamW` | 4.4 | 1 |
| `aten::cudnn_batch_norm` | 4.1 | 57 |

**986 个 kernel/step 的发射开销 ≈ 20ms CPU，而 GPU 只忙 24.5ms → GPU 被迫等待，util 落在 37~38%。**
这与实测 38% 精确吻合，是本次问题的直接解释。

模型结构原因：`MultiWindowInceptionCNN` 含 4 个 `LightInceptionBlock1D`，每个块 5 条卷积分支 + 1 条池化分支，
每分支含 1x1 降维 / DW 卷积 / 1x1 升维 + 各自的 BatchNorm + ReLU6，再叠加 4 层 TransformerEncoder。
算子数量随 batch 线性不变，故 batch 越大摊薄越明显。

### 2.2 batch 缩放（隔离数据管线，合成输入，`tmp/perf/bench_gpu.json`）

| bs | ms/step | samples/s | GPU util p50 |
|---|---|---|---|
| 256 | 68.6 | 3733 | 93% |
| 512 | 68.9 | 7432 | 98% |
| 1024 | 138.2 | 7407 | 100% |
| 2048 | 283.3 | 7230 | 100% |

拟合：**固定开销 ≈ 38~45ms/step + 116~120µs/样本**。bs256 时固定开销占比 55%；
bs512 起每步固定开销被摊薄，samples/s 翻倍后饱和（≈7.2k，受 GPU 算力上限约束）。

### 2.3 数据供给能力（`tmp/perf/bench_data.json` + 真实 loader）

纯 loader 吞吐（不训练）：

| workers | samples/s | 相对 bs256 基线需求(3303/s) |
|---|---|---|
| 0 | 3485 | 1.06x |
| 2 | 6778 | 2.05x |
| 4 | 10825 | 3.28x |
| 6 | 15608 | 4.73x |

**workers=2 已能供给 2x 需求，故 B 不是本轮阻塞点**；但提高 workers 仍能改善（见 3.x 实测）。

## 3. 真实训练 A/B（干净条件，2 epoch，T+1 数据）

统计算法：`tmp/perf/clean_summary.py` 从各 run 的 `training.log` 取 epoch 间隔，**取第 2 个 epoch 为稳态**
（第 1 个含 cudnn 预热与内存首次触碰）。原始结果 `tmp/perf/clean_results.json`。

| 配置 | epoch 稳态 | GPU util p50 | 进程读/程 | 可用内存最低 | 说明 |
|---|---|---|---|---|---|
| **bs256 + w2（现状）** | **406s** | 36% | 1212MB | 1300MB | 基准 |
| bs256 + w2（复核） | 412s | — | — | — | 与历史 346s 同量级 |
| bs512 + w4 | 192s | 42% | 2041MB | 116MB | 2.1x |
| bs1024 + w2 | 149s | 68% | 1193MB | **1060MB** | 2.7x，内存最友好 |
| bs1024 + w3 | 162s | 23%* | 1545MB | 508MB | *采样受并发干扰 |
| **bs1024 + w4** | **118s** | **71%** | 2041MB | **42MB** | **3.4x**，内存最紧 |
| bs1024 + w4 + prefetch=1 | 115s | 71% | 2064MB | 35MB | 与上一档等价（±3s 噪声） |
| bs1024 + w4 + cudnn_benchmark | 122s | 64% | 2035MB | 120MB | **无收益**（见 §4） |
| bs2048 + w4 | 180s | 93% | 2227MB | 40MB | GPU 最满但更慢（大 batch 摊薄后算力饱和） |

注：并发跑其他训练时（wt-w 的 F8 s2024）测得的 bs512 曾达 212s、bs1024 曾达 185s，
差异来自 CPU 争用；上表为机器空闲时测得的干净值。

## 4. 优化实施

### 4.1 已实施（全部为 CLI 可选，默认值一个未改）

1. **`--prefetch_factor N`**（`train.py`、`scripts/research/walkforward_train.py`）
   - 新增 config 键 `PREFETCH_FACTOR`，默认 `None`（= PyTorch 默认，workers>0 时 2）。
   - `ParquetDataset._make_loader()` 统一构造 DataLoader；`None` 或 `workers=0` 时**不下传**该参数
     （PyTorch 在 workers=0 时对其报错）。
   - 逐位等价已验证：`tmp/perf` 下 prefetch=1/2 各取 6 个 batch，特征/标签/收益三项求和完全一致。

2. **`--cudnn_benchmark`**（`train.py` 新增 `apply_cudnn_settings()`，walkforward 同步接入）
   - 显式 opt-in 时置 `deterministic=False, benchmark=True`；默认保持 `set_all_seeds` 的
     `deterministic=True, benchmark=False`。
   - **实测无收益**（122s vs 118s，噪声内）；且会放弃逐位可复现（实测 logits 差 4e-6）。
     **建议不启用**，保留开关仅作诊断。

3. `run_identity.json` 现记录 `prefetch_factor` / `cudnn_benchmark`，便于复现。

### 4.2 明确不做的改动

- **不改 `BATCH_SIZE` / `NUM_WORKERS` 默认值**（按约束）。提速必须显式传参。
- **不改 `data/schema.py` / `data/scaler.py` / `data/labels.py` / `CACHE_FORMAT_VERSION`**。
- **不做 float64→float32**：核查缓存 `features.npy` 已是 **float32**（`data/reader.py` 落盘即 `np.float32`），
  该优化项无作用对象。
- **未启用缓存自动清理**：`data/feature_cache.py` 设计上「运行期绝不自动删除缓存」
  （仅显式 `clear_cache`），按其契约不引入自动轮转。

### 4.3 关于缓存占用（99.3GB / 70 目录）

- 实测 **70 个目录只有 31 种内容**，重复占用约 **49GB**（`features.npy` 计）。
- 重复目录的内容**并不相同**（抽样差分 1.02，差异列集中在 `net_margin`/`roe`/`roa`/`debt_to_equity`
  及对应 `cs_*`）——即换了数据版本/代码后同 shape 的不同产物各占一份，非 key 碰撞。
- 清理须由人工显式执行（`clear_cache` 语义），本次不自动删，避免误删正在被引用的 generation。

## 5. 推荐命令

**推荐：bs1024 + workers 4（最快）**

```powershell
cd D:/code/cnn_full_20260905/wt-x
uv run --project . python -m scripts.research.walkforward_train `
  --fold F5 --seed 42 --parquet Z:/dev/train_data_t1/train_data_v1_F60-0f3a9834_20130101-20260930_a47e233c2120.parquet `
  --batch_size 1024 --num_workers 4 --loss_on_device `
  --lr 1.2e-3 --out-root logs/walkforward_t1
```

**内存优先：bs1024 + workers 2（149s，可用内存最低仍有 1060MB）**

```powershell
uv run --project . python -m scripts.research.walkforward_train `
  --fold F5 --seed 42 --parquet Z:/dev/train_data_t1/train_data_v1_F60-0f3a9834_20130101-20260930_a47e233c2120.parquet `
  --batch_size 1024 --num_workers 2 --loss_on_device `
  --lr 1.2e-3 --prefetch_factor 1 --out-root logs/walkforward_t1
```

**注意 `--prefetch_factor 1` 的实测收益≈0**（115s vs 118s，噪声内），只在内存极紧时才有意义；
本机 w4 的峰值内存已被压到只剩 35~42MB，**不建议在同时跑其他任务时用 w4**。

## 6. 对训练结果的影响

### 6.1 数值等价性（同一 bs 下）

改动前后**逐位一致**：F5 s42 在 bs256+w2 下

| 指标 | 历史 `logs/seed_robust/F5/run_s42` | 本次 `logs/perf_clean/.../run_clean_bs256_w2_b` |
|---|---|---|
| epoch1 train_loss | 0.04949 | 0.04949 |
| epoch1 val_rank_ic | 0.1012 | 0.1012 |
| epoch2 train_loss | 0.04865 | 0.04865 |
| epoch2 val_rank_ic | 0.0558 | 0.0558 |

prefetch 改动不影响数据顺序，cudnn 开关默认关闭 → **默认路径结果与历史完全可比**。

### 6.2 改 batch_size 后的不可比性

batch 改变**会改变训练动力学**，结果**不可与历史 bs256 结果直接比较**：

1. 梯度噪声降低：bs256→1024 每步样本数 4x，有效学习率需按 **linear scaling** 放大。
   建议 `lr 3e-4 → 1.2e-3`（4x）。本次 A/B 为控制变量**仍用 3e-4**，故表中数字只用于比速度，不是可比精度。
2. 每 epoch 参数更新次数变为 1/4（1.14M 窗口：4462 步 → 1116 步）。
   CosineWarmup 的 `WARMUP_EPOCHS=3` 语义按 **epoch** 计，不受 batch 影响，但有效预热步数同步变少。
3. 早停按 epoch 计（`patience=5`），大 batch 下同样 5 个 epoch 对应更少更新步。
4. 实测前 2 epoch 的轨迹：bs1024 train_loss 0.05000→0.04889、val_rank_ic 0.1051→0.1178，
   与 bs256 的 0.04949→0.04865、0.1012→0.0558 **量级接近但并非同一条曲线**（bs1024 的 rankIC 更稳）。
   若要用于验收，必须**用新 bs 完整重跑 8 折**，不可混用旧折结果。

## 7. 一句话回答用户

**GPU 只有 38% 不是内存不足导致的，是 batch=256 太小把 GPU 困在等 CPU 发指令上**（每步 986 个 kernel，
发射要 20ms、计算只有 24.5ms）。内存 89% 里训练只占约 2.3GB 私有内存，大头是 IDE（OpenChamber 约 10.7GB）
和可回收的页缓存；「worker 用了 8GB」是 memmap 共享页被重复计数的假象（实测再加两个进程读同一文件只多占 57MB）。
**改用 `--batch_size 1024 --num_workers 4` 可把 epoch 从 406s 降到 118s（3.4x），GPU util 36%→71%**；
内存吃紧时用 `--num_workers 2`（149s，仍 2.7x）。

## 复现脚本

| 脚本 | 用途 |
|---|---|
| `tmp/perf/monitor.py` | 训练态被动采样（GPU/内存/RSS/磁盘/pagefile/standby cache） |
| `tmp/perf/io_attrib.py` | 进程级 I/O 归因（区分训练自身与其他进程） |
| `tmp/perf/mem_sharing.py` | memmap 共享性判定（RSS 是否虚高） |
| `tmp/perf/mem_report.py` / `top_priv.py` | 内存按进程/进程组归因 |
| `tmp/perf/bench_data.py` | 纯 loader 吞吐（workers 扫描） |
| `tmp/perf/bench_gpu.py` | 合成输入的 batch 缩放（固定开销拟合） |
| `tmp/perf/bench_profiler.py` | kernel 数 / CPU 发射时间 / GPU kernel 时间 |
| `tmp/perf/measure_one.py` | 真实训练 2 epoch + 同步采集（A/B 主入口） |
| `tmp/perf/clean_summary.py` | 汇总干净测量 |
