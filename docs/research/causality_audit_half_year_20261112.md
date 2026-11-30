# half_year 训练协议因果性审计（2026-11-12）

> 目的：为 v2 折集 × `train_protocol="half_year"` 链路单独做「无未来函数、无特征泄漏」核验。
> 已有 `causality_audit_v2_20261109.md` 的审计对象是 **expanding** 协议（HEAD `c84abfe`，
> 19 项 A1–F19）；half_year 是其后新增的训练协议派生，**不复用该结论**，本文独立取证。
> 断言范围为 §6 明示的覆盖边界。

---

## 0. 范围与口径

| 项 | 内容 |
|---|---|
| 审计对象 | 当前 main `d426647`（`folds_v2_for_protocol` / `half_year_train_start` / `walkforward_train` 训练链路） |
| 受审产物 | `logs/walkforward_v2_halfyear/{F1..F10}/run_s42/`（`run_identity.json` / `config.json` / `epoch_metrics.json` / `training.log`）与 `logs/walkforward_v2_halfyear_fullcalendar/{F1..F10}/preds_meta.json` |
| 对照产物 | `logs/walkforward_v2/{F1..F10}/run_s42/`（expanding，仅用于「val/test 是否逐位相同」对照） |
| 特征缓存 | `E:\cnn_cache`（只读）；按各折 `config.json` 的完整参数**重新派生 cache key** 反查，不靠目录名猜 |
| 只读边界 | 不重跑训练 / 推理 / 回测；不写 `logs/`；不写 cache；不改既有审计文档 |
| 探针脚本 | `tmp/audit_halfyear.py` 等（`tmp/` 被 gitignore，脚本不入库；输入/输出要点见 §7） |
| 审计时点 | 2026-11-12 |

### 0.1 折窗派生函数的语义差异（不涵盖身份/CLI/路径改动）

本节只说明**折窗派生函数**的语义差异；half_year 的引入同时涉及协议身份校验（`scripts/research/protocol_identity.py`）、
CLI（`scripts/research/walkforward_train.py:145` 的 `--train_protocol`）、独立 out-root（`walkforward_train.py:108-141`
`HALF_YEAR_OUT_ROOT_BY_FOLD_SET` / `resolve_out_root`，并由 `assert_out_root_writable` 守卫）与缓存 key
（`data/feature_cache.py:109` 把 `max_windows_per_code` 写入 key）等其他改动，那些不在本节范围内，由 §3/§4 分别处理。

`scripts/research/walkforward_folds_v2.py:116-135`：`half_year` 只把 `train_start` 换成
`half_year_train_start(train_end)`，`train_end`/`val`/`test` 原样保留。

```
def fold_v2_for_protocol(fold, protocol="expanding"):
    if protocol not in TRAIN_PROTOCOLS: raise ValueError(...)
    if protocol == "expanding": return fold
    return replace(fold, train_start=half_year_train_start(fold.train_end))   # :126
```

`scripts/research/walkforward_folds.py:119-129` 的实现以**日历月**为粒度（往前 6 个完整日历月，
返回该月首日），因此 `train_start` 与 `val_start` 严格首尾相接，不产生日级缝隙。

---

## 1. 结论摘要

**在本文 §6 的覆盖边界内，未发现 half_year 特有的未来函数或特征泄漏。**

| # | 风险点 | 结论 | 关键证据 |
|---|---|---|---|
| 1 | warmup context 行是否进入标签 | **通过**（20 个训练/验证帧 context 标签数均为 0） | `data/reader.py:586-593`；§2.1 实测 |
| 2 | train/val/test 三窗严格不重叠、时间有序 | **通过**（10/10 折） | §2.2 逐折实测 |
| 3 | 训练是否读到 val/test 窗 | **静态路径/元数据未见 test 读取**（`TEST_START/END=null`、`test_window.read=false`、日志关键字零命中、`build_fold_args` 不下传）；**实际 IO 未追踪**（无 strace/ETW/reader 钩子）→ 见 §6.1 | §2.3 + §6.1 |
| 4 | early stop 是否只看 val | **通过**（10/10 折 `argmax(val_rank_ic) == best_epoch`） | §2.4 实测 |
| 5 | 是否引入跨折未来信息 | **通过**（未来折重叠 0；train 窗复用前折 val / 前二折 test 是滚动语义） | §2.5 实测 |
| 6 | `folds_v2_for_protocol('half_year')` 的 val/test 与 expanding 逐位相同 | **通过**（代码断言 + 10 折产物窗 + val 缓存逐字节） | §2.6 实测 |

附加核验（非题目 6 点，但属同一链路）：§3.1 训练窗内逐位等同 expanding 同窗数据；§3.2 标签
horizon 用价不越窗；§3.3 账本/推理侧身份可回溯。两条**协议级观察**（非泄漏）见 §4。

**未通过或无法验证的项**：6 项中 5 项有静态/产物证据支撑（#1/#2/#4/#5/#6）；第 3 项仅**静态路径/元数据未见 test 读取**，
其**运行时 IO 未追踪**，属「未验证」。源数据层 PIT 同样未做，见 §6，两项均不得读作通过。

---

## 2. 逐项证据（题目 6 个风险点）

### 2.1 warmup context 行绝不作为标签日

**代码路径**

```text
data/reader.py:282-303   apply_time_filter_with_context
                          → start_date 之前的行取每 code 末尾 context_limit 行，标 _transform_context=True
data/reader.py:584-593   valid_starts 的构造
    label_pos = s + cfg.seq_len - 1
    if is_context[label_pos]: continue          # ← context 行永远不能当标签日
    if require_labels and np.isnan(future_ret[label_pos]): continue
data/reader.py:79-83     context_limit_for：relative 非 rolling → max(seq_len-1, 1) = 59
data/dataset.py:403-406  __getitem__ 的 label_pos = s + seq_len - 1（与 valid_starts 同口径）
```

**实测**（探针 P1，20 个 train/val 帧全量，非抽样）

`ctx_labels` = 标签行落在该 code 的 context 前缀内的窗口数（取法：逐 code 统计
`kline_time < start_date` 的行数 `ctx_counts`，再判 `label_row - code_offset < ctx_counts`）。

```
fold role       cache               rows    n_win  ctx_labels
F1   training   3aaea9764aedd2b6  623865   375645           0
F1   validation 3537ebe32eeb0226  667160   410120           0
F2   training   c91afc2e593921c1  667160   410120           0
F2   validation 12574e0b123ae5db  682234   407764           0
F3   training   017b824252a0e92d  682234   407764           0
F3   validation 41de8ca3b27d0948  750263   457593           0
F4   training   5a9bdb82e8db5ece  750263   457593           0
F4   validation a4f0b2d92edf25bd  773934   465234           0
F5   training   f656cb20183ca032  773934   465234           0
F5   validation d81104b41fafa77a  829191   508591           0
F6   training   ae1d334838ad865e  829191   508591           0
F6   validation 6b5f650b6e1748b8  838580   505310           0
F7   training   b63951c330f68d8f  838580   505310           0
F7   validation ec6a591b92396de4  882448   539868           0
F8   training   569d718ac2ce89db  882448   539868           0
F8   validation d5f718712e13df87  881530   531390           0
F9   training   74cd98309c18cf6c  881530   531390           0
F9   validation fdf823090a6fdca2  915401   562461           0
F10  training   6d95d59c3905eab8  915401   562461           0
F10  validation 9642ef81bfb6cd7e  895318   539928           0
```

另：所有 20 帧的 `label_min >= window.start`、`label_max <= window.end`（见 §2.2 表），
即标签日既不落 context，也不越出声明窗。

### 2.2 三窗严格不重叠、时间有序

`validate_folds_v2_for_protocol` 的窗口断言在 `scripts/research/walkforward_folds_v2.py:203-233`
（`_validate_v2_windows`）：`train_start < train_end < val_start <= val_end < test_start <= test_end`，
且 test 窗按序首尾相接、覆盖端点固定。`walkforward_train.py:676-681` 在训练前调用它。

**实测**（`run_identity.json` 逐折）

```
fold  train_start expected(=half_year_train_start(train_end))  6m_ok  train_end<val_start  val_end<test_start  test_read  protocol
F1    2019-10-01  2019-10-01                                  True   True                 True                False      half_year
F2    2020-04-01  2020-04-01                                  True   True                 True                False      half_year
F3    2020-10-01  2020-10-01                                  True   True                 True                False      half_year
F4    2021-04-01  2021-04-01                                  True   True                 True                False      half_year
F5    2021-10-01  2021-10-01                                  True   True                 True                False      half_year
F6    2022-04-01  2022-04-01                                  True   True                 True                False      half_year
F7    2022-10-01  2022-10-01                                  True   True                 True                False      half_year
F8    2023-04-01  2023-04-01                                  True   True                 True                False      half_year
F9    2023-10-01  2023-10-01                                  True   True                 True                False      half_year
F10   2024-04-01  2024-04-01                                  True   True                 True                False      half_year
```

`half_year_train_start` 的「恰 6 个日历月」也被单元测试独立断言
（`tests/unit/scripts/test_walkforward_folds_v2_halfyear.py:83-91`
`test_train_window_is_six_calendar_months`），本次运行该套件通过（§5）。

### 2.3 训练读不到 test 窗

**代码路径（三重）**

```text
scripts/research/walkforward_train.py:231-233   build_fold_args：TEST 窗刻意不下传
    args.test_start = None
    args.test_end = None
scripts/research/walkforward_train.py:454-455   cfg["TEST_START"] = None; cfg["TEST_END"] = None
scripts/research/walkforward_train.py:500-507   只构造 train/val 两个 loader（无 test loader）
train.py:462-463, 517-519                       即使收到 TEST_*，也只记一条日志，不建数据集
scripts/research/walkforward_train.py:638       run_identity 写 test_window.read = False
```

**实测**

- 10/10 折 `config.json` 的 `TEST_START`/`TEST_END` 均为 `null`。
- 10/10 折 `run_identity.json` 的 `test_window.read` 为 `false`。
- 10/10 折 `training.log` 中 `test`/`TEST` 关键字命中数 **0**。
- `walkforward_train.py` 全文件 `test|TEST` 命中 10 行，逐一归类：
  `:28`/`:47` 注释、`:72` 是 `backtest.` 模块路径（子串误命中）、`:231-233` 注释 + `args.test_*=None`、
  `:454-455` `cfg["TEST_*"] = None`、`:460` 日志字符串、`:638` `run_identity` 的 `read:False`。
  **无任何一处读取 test 窗数据**。

> 边界：这是**代码路径 + 配置 + 元数据**的三重静态证据，**不是运行时 IO 追踪**（见 §6.1）。
> 训练确实会读 val 窗——那是 early stop 的正常需求，不是泄漏。

### 2.4 early stop 只看 val

**代码路径** `scripts/research/walkforward_train.py:583-619`

```text
val_res = _validate(model, val_loader, criterion, device, val_dates, val_rets)   # :583 只对 val loader
score = val_res["rank_ic"] if resolved_metric == "rank_ic" else -val_res["loss"] # :592
improved = np.isfinite(score) and score > best_score + 1e-6                     # :604
```

`_val_targets`（:274-288）只从 `val_dataset` 取 `(决策日, future_ret)`；训练循环内无任何 test 数据参与。

**实测**：`epoch_metrics.json` 的 `history` 全量重算，`metric="rank_ic"`、`degraded=false`（10/10），
且 `best_epoch == argmax(val_rank_ic)`、`best_score == max(val_rank_ic)`（10/10，逐位相等）：

```
F1  best_epoch=8  picked=0.051266090  max=0.051266090
F2  best_epoch=6  picked=0.010016619  max=0.010016619
F3  best_epoch=14 picked=0.020302921  max=0.020302921
F4  best_epoch=15 picked=0.089314820  max=0.089314820
F5  best_epoch=1  picked=0.063129236  max=0.063129236
F6  best_epoch=1  picked=0.088535170  max=0.088535170
F7  best_epoch=1  picked=0.108087940  max=0.108087940
F8  best_epoch=3  picked=0.086704845  max=0.086704845
F9  best_epoch=9  picked=0.094405563  max=0.094405563
F10 best_epoch=9  picked=0.072598258  max=0.072598258
```

`best_epoch` 与 `run_identity.json` 的 `best_epoch`/`best_score` 亦逐折一致。

### 2.5 跨折：无未来折信息

half_year 的 train 窗 = `train_end − 6 月`。因为 v2 折表里前折的 `val`/`test` 也各是半年块，
所以 `train` 窗与**过去**折的窗口重合是必然的（这是滚动验证语义，不是泄漏）。真正要排除的是
**未来折**数据。

**实测**（窗口闭区间交集计数，探针 P3）

```
fold  train                     =prev val  =prev2 test  future overlap
F1    2019-10-01~2020-03-31     False      False        0
F2    2020-04-01~2020-09-30     True       False        0
F3    2020-10-01~2021-03-31     True       True         0
...
F10   2024-04-01~2024-09-30     True       True         0
```

`=prev val` 与 `=prev2 test` 是**完全相等**（不是部分重叠）：half_year 训练窗恰好等于
「上一折的 val 窗」，也恰好等于「上上折的 test 窗」。这一点在 expanding 下不存在（expanding 训练窗
从 2015-07 起膨胀）。它**不构成**未来信息：所用数据全部早于本折 `val_start`。
`future overlap` 列对 10 折全部为 0。

**为什么这仍然安全**：`val`/`test` 只在**各自那一折**参与「早停选择 / 回测评估」；被后续折当训练数据
复用时，后续折的模型是在其自身的 `val`/`test` 之外做的选择，判据本身没有把未来折的评估结果反馈给
更早的折。风险只在于**折级独立性**（相邻折训练集高度相关），这是滚动验证的固有性质，不是未来函数。

### 2.6 `folds_v2_for_protocol('half_year')` 的 val/test 与 expanding 逐位相同

**代码断言** `scripts/research/walkforward_folds_v2.py:148-179`

```text
validate_folds_v2_for_protocol(folds, protocol):
    1) fold.train_start == (TRAIN_START_V2 or half_year_train_start(train_end))
    2) (train_end, val_start, val_end, test_start, test_end) 必须与 FOLDS_V2 同折逐位相同  # :172-178
    3) 再跑协议无关的 _validate_v2_windows(folds)
```

**断言真实生效**（本次现场执行，非仅读代码）：

```
validate_folds_v2_for_protocol(folds_v2_for_protocol("half_year"), "half_year")  → PASS
folds_v2_for_protocol("expanding") is FOLDS_V2                                    → True
每折 (train_end,val_start,val_end,test_start,test_end) 与 expanding 逐位相同     → True (10/10)

负例（必须 raise，全部 raise 成功）:
  mutate val_start  → ValueError: F1: protocol=half_year 只允许改 train_start…
  mutate test_end   → ValueError: F1: protocol=half_year 只允许改 train_start…
  expanding 折表按 half_year 校验 → ValueError: F1: half_year 要求 train_start=2019-10-01，实际 '2015-07-01'
  folds_v2_for_protocol("halfyear") → ValueError: 未知训练协议 'halfyear'
```

**产物层**（`run_identity.json` 10 折）：

```
val_window / test_window / train_end 与 logs/walkforward_v2/{F} 逐位相同：10/10
n_val 与 expanding 相同：10/10       n_train 与 expanding 不同：10/10
```

**缓存层**（强于元数据）：按各自 `config.json` 派生 val cache key，比较 8 个数组文件的 SHA256
（`features/future_ret/kline_time/discrete/window_starts/window_code_ids/open/close`）：

```
F1..F10  val 缓存内容在 half_year 与 expanding 两臂之间全部逐字节相同（10/10）
```

注意两者的 cache **key 不同**（`3537ebe32eeb0226` vs `ba637eacd584340c` 等），原因是两臂
`MAX_WINDOWS_PER_CODE` 不同（250 vs `null`）而被写进 key（`data/feature_cache.py:109`）；
内容相同是因为 half_year 下上限从未触发（见 §4.1）。这恰好说明「key 不同 ≠ 内容不同」，
也说明 val 数据本身没有被 half_year 改动。

---

## 3. 附加核验

### 3.1 half_year 训练窗内的数据就是 expanding 的子集（逐位）

若 half_year 引入了额外的特征处理或泄漏，会在同一日历窗口内与 expanding 不一致。实测在
**声明训练窗内**（`train_start <= date <= train_end`）逐行逐列比对：

```
fold  in-window rows  dates  feat diffs(>1e-6)  max_feat  label diffs(>1e-9)  max_label
F1             419493    119                 0         0                   0          0
F3             460199    118                 0         0                   0          0
F8             599498    123                 0         0                   0          0
F10            619120    123                 0         0                   0          0
```

（比对对象：half_year train 缓存 vs expanding train 缓存，按 `(code, kline_time)` 取交集；
特征含全部 80 列，标签为 excess `future_ret`。）

结论：half_year 只改「取哪一段」，未改「怎么算」。窗内特征与标签与 expanding 逐位相同。

### 3.2 标签 horizon 用价不越窗

`data/labels.py:6-19` `_future_ret_open_open`：`future_ret[t] = open[t+1+H]/open[t+1]-1`，
即标签日 `t` 需用到 `t+1+H` 行的价格。对 20 个 train/val 帧，取每个窗口的 `label_row + 1 + H`
并检查其日期与「该 code 末尾行距」：

```
fold role         last_label   max_price_used  window_end   within  margin_rows(min)
F1   training     2020-03-16   2020-03-31      2020-03-31   True    0
F1   validation   2020-09-15   2020-09-30      2020-09-30   True    0
...
F10  validation   2025-03-14   2025-03-31      2025-03-31   True    0
```

20/20：`max_price_used <= window_end`，且 `end_row - used_row >= 0`
（`reader.py:577-582` 的 `max_s = n - seq_len - horizon` 保证窗口末行之后仍有 H 行）。
即标签永远只用**本窗内**的未来价，不会伸进本折的 `val`/`test`。

### 3.3 训练 → 推理 → 回测身份可回溯

- `run_identity.json` SHA256 与 `preds_meta.train_identity_sha256` 一致：10/10。
- `preds_meta.train_identity` 的 `train_window`/`val_window`/`test_window`/`train_protocol`/
  `source_best_epoch`/`source_n_train`/`source_train_git_head` 与对应 `run_identity.json`
  逐字段相等：10/10。
- `preds_meta.checkpoint_sha256` 与 `{F}/run_s42/best_model.pth` 的实际 SHA256 一致：10/10。
- `preds.npz` 实际 SHA256 与 `preds_meta.preds_sha256` 一致：10/10。
- `preds_meta.declared_window` 的预测日期不越界：10/10（`over_end=0`、`under_start=0`）。
- 推理侧 `require_labels=false`、`role="evaluation"`（`scripts/eval_bins_mapping.py:289-291`），
  推理不依赖未来标签。

`protocol_identity` 的 fail-closed 行为现场验证：

```
half_year run_identity + request half_year   → PASS
half_year run_identity + request expanding    → ValueError(训练协议与产物身份不一致)
expanding run_identity + request half_year    → ValueError
halfyear preds_meta    + request half_year    → PASS
halfyear preds_meta    + request expanding    → ValueError
```

---

## 4. 协议级观察（非泄漏）

### 4.1 half_year 下 `MAX_WINDOWS_PER_CODE` 上限从未触发

half_year 产物 `config.json` 逐折 `MAX_WINDOWS_PER_CODE=250`，expanding 逐折为 `null`。
实测每 code 窗口数：

```
fold role         codes  win_max  win_median  codes_at_cap(>=250)
F1   training      3546      108         108                    0
F1   validation    3672      114         114                    0
...
F10  training      5042      112         112                    0
F10  validation    5077      107         107                    0
```

全部 < 250，**采样在 half_year 十折从未触发**（下采样是 `np.linspace` 对 `valid_starts` 的均匀抽取，
`reader.py:598-602`，只影响窗口密度，不引入跨 code/跨日信息）。因此该上限差异不改变数据内容，
只让 half_year 与 expanding 的 cache key 不同。这一点不影响因果性结论，但记录在案以免被误读为
「half_year 做过采样收缩」。

### 4.2 half_year 的 warmup context 占比显著更高（同折对比）

因为训练窗只有半年，`seq_len-1=59` 行 warmup 占比被动放大：

```
案                     rows     ctx_rows   ctx%   windows   windows 触及 context
F1 half_year  train   623865     204372   32.8%    375645           54.4%
F3 half_year  train   682234     222035   32.5%    407764           54.5%
F3 expanding  train  4459139     147730    3.3%   4184249            3.5%
F1 expanding  train  3535401     147730    4.2%   3286831            4.5%
```

「触及 context」= 窗口起点落在 context 前缀内，即该窗口把部分 context 行当 warmup 输入（**允许**）。
这与 v2 审计 §4.1/§4.2 记录的机制一致：context 行上的 `cs_*`/`mkt_*` 是在**不完整股票池**的同一
交易日内重算的（`data/cs_mkt.py:32-42`、`:94-124`，都只按同日截面，不含未来），以及 excess 均值
按各数据集自身帧计算（`data/labels.py:118-148`）。实测同折 context-only 行差异**只**出现在
(a) 该帧 slice 的第 0 行（缺少 `close[t-1]`）和 (b) 截面股票池不同的日期；在**股票池相同的日期上
差异为 0**（F3 窗内 460,199 行 0 差异，见 §3.1；F1 val 与 F3 train 的 115 个共同 context 日期
股票池全部不同，故无「等池日期」可比对行）。

**判定**：这是口径差异，不是未来信息。half_year 只是让这类行在训练样本中的**比例**变高。

---

## 5. 既有回归测试

```
$env:PYTHONPATH='.'
D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m unittest \
  tests.unit.scripts.test_walkforward_folds_v2_halfyear \
  tests.unit.scripts.test_walkforward_folds_v2 \
  tests.unit.scripts.test_walkforward_cache_isolation \
  tests.unit.data.test_causality_truncation \
  tests.unit.data.test_identity
→ Ran 67 tests in 16.212s / OK
```

覆盖：half_year 折派生（6 日历月、val/test 逐位同 expanding、负例拒绝、out-root 隔离）、
缓存隔离、截断不变性、数据 identity。

---

## 6. 覆盖边界（逐条，必须与结论一起读）

> 编号约定：下文 `§6.k` 指本节第 k 条（如 `§6.1` = 第 1 条「未重跑训练/推理/回测 + 未做运行时 IO 追踪」）。

1. **未重跑训练 / 推理 / 回测。** 所有结论来自代码路径 + 既有产物 + 只读缓存。
   「训练从不物理读取 test 窗」是**代码路径 + `TEST_*=None` + `run_identity.test_window.read=false`
   + `training.log` 无 test 关键字**四重静态/元数据证据，**未做运行时 IO 追踪**
   （没有 strace/ETW/parquet reader 审计钩子）。→ **该项属「未验证」，不属「已通过」。**
2. **未验证源数据层 PIT。** `parquet` 的 `kline_time` 时间戳语义、R 组财务因子（`roe`/`roa`/
   `net_margin`/`gross_margin` 等）的 as-of 正确性属源数据层审计。本次只核对了
   `run_identity.parquet` 记录的 `size/mtime_ns/row_count` 与当前文件一致（10/10 折同一路径、
   `size=4668433077`、`mtime_ns=1793876832175331900`、`row_count=12404539` 全部吻合），
   **这不等于**验证了 PIT。→ 源数据 PIT 仍为未覆盖。
3. **未做运行时 IO 追踪**（同 1），也未对 dataloader 逐 batch 采样审计「某 epoch 是否出现过
   val 日期」。
4. **warmup context 探针已做**（§2.1、§4.2）：用的是**训练期产出的缓存** `E:\cnn_cache`
   （含 `window_starts`/`window_code_ids`/`offsets`/`n_per_code` 与 `features.npy`），
   **不是**从源 parquet 重新跑一遍 `context_limit_for` 选行逻辑。缓存本身由同一份
   `reader.py` 生成且与 `n_train`/`n_val`/窗口边界逐折吻合，但「从源 parquet 到缓存」这一段的
   选行正确性未被独立重算。
5. **未验证逐位可重训**：`best_model.pth` 只核对了 SHA256 与 `preds_meta` 记录一致；
   没有独立重训并比对权重。十折训练的 `git_head` 跨 9 个提交（`959f35cf`…`535064b1`），
   其中 `scripts/research/protocol_identity.py` 有 3 个 blob 版本（属写路径守卫，不进数据管线）；
   `walkforward_train.py` / `walkforward_folds*.py` / `data/*.py` / `config/defaults.py`
   13 个关键文件的 blob（训练/特征/数据/配置链） 在**全部 9 个 head 上均与 main `d426647` 相同**，故训练链路代码无漂移。
6. **未覆盖推理/回测侧的执行与费用因果性**（T/T+1 成交、费率、基准口径）。那部分沿用
   `causality_audit_v2_20261109` 的 E15/E16 代码路径结论，本文只核验了 half_year 侧身份透传
   与预测窗覆盖（§3.3），**未重测**。
7. **本审计不解除任何门禁**：`st_verification="unverifiable"`、`formal_acceptance="hypothesis_only"`、
   `formal_execution_gate_passed=false` 不变；**ST / 行业 PIT / 税务门禁未解除**。
   `#10 因果性` 未作正式宣告。
8. **结论不改变判据结果**：half_year 十折联合账面代理仍为 **6/10**（F3/F6/F7/F10 未过），
   退市股归零敏感性口径 5/10。本审计只回答「有无未来函数/特征泄漏」，不回答「策略是否通过」。

---

## 7. 复现方式

探针脚本位于 `tmp/`（被 `.gitignore` 忽略，不入库）。要点：

| 探针 | 脚本 | 输入（只读） | 判定依据 |
|---|---|---|---|
| P1/P2/P3/P4/P5 | `tmp/audit_halfyear.py` | `logs/walkforward_v2_halfyear/{F}/run_s42/{run_identity,config}.json`、`logs/walkforward_v2/{F}/run_s42/{run_identity,config}.json`、`E:\cnn_cache` | P1 `ctx_labels==0` 且标签/用价不越窗；P2 val/test 窗 + val 缓存 8 数组 SHA 相同；P3 future overlap==0；P4 F3 窗内 0 差异；P5 context 占比 |
| 跨帧差异归因 | 会话内 `python -` 内联脚本（未落盘） | 同 P1 缓存 | 差异行必须落在 slice 第 0 行或「股票池不同的日期」；等池日期差异 == 0 |
| 多折窗内逐位 | 会话内 `python -` 内联脚本（未落盘），对 F1/F3/F8/F10 重复 P4 口径 | 同 P1 缓存 | 特征/标签差异均为 0 |
| 折派生负例 | 会话内 `python -` 内联脚本 | 无 | 4 组负例全部 raise |
| 身份 fail-closed | 会话内 `python -` 内联脚本 | 真实产物 5 组 | half_year↔expanding 交叉请求全部 raise |

四个内联脚本未落盘；`tmp/` 保留的是 `audit_halfyear.py` / `causality_probe.py` / `cache_label_probe.py` /
`label_context_probe.py` / `overlap_probe.py` 五个只读探针（外加 `FINAL_STATUS` 改动前后的 `orig_fs.md`/`new_fs.md`
快照，共 7 文件），已原样归档至 `D:\code\cnn_evidence\halfyear_causality_20261112\tmp\` 并带 `SHA256SUMS.csv`。

除上表四个内联项外，本文另有若干「实测」在 `tmp/` 中**同样没有脚本原件**（如 `training.log` 关键字计数、
`preds_meta`/权重/`preds.npz` 的 SHA 对照、`protocol_identity` 交叉请求、每 code 窗口数 `win_max/win_median`、
`run_identity.parquet` 的 stat 比对、十折 `git_head` 集合）。逐条缺口清单见归档
`MANIFEST.md` §4.2：**这些数字按文档记载的判定条件可复现，但不存在当时的脚本原件，重写探针不得冒充原件。**
其中 `overlap_probe.py` 的 F10 val 硬编码 key 指向的是**同窗、同 `n_windows`（539,928）的另一份 `cap=500` 缓存**，
不是 F10 训练实际命中的 `cap=250` key（`9642ef81bfb6cd7e`）。**仅凭同窗与同窗口数不能推出两者内容等价**
（`features`/`window_starts`/`code_ids` 未做对照），因此**该探针的结果只支持它实际读取的那份副本**，
不能作为「F10 训练实际 key」或「内容等价」的证据。见同一 `MANIFEST.md` §4.3。

`audit_halfyear.py` 按其实际读取的配置派生 key 所得的其他结论（如十折 val 缓存 8 数组 SHA256 相同）
**不依赖** `overlap_probe.py` 的硬编码 key，故不受本节影响。

运行要求：

```bash
cd <worktree>
$env:PYTHONPATH='.'
D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe tmp/audit_halfyear.py
```

缓存按 `config.json` 的完整参数派生 key（`max_windows_per_code` 也在 key 内），因此
expanding 与 half_year 的 val 缓存虽有不同 key，内容 SHA 仍可逐字节比对。

---

## 8. 与 `causality_audit_v2_20261109` 的关系

| 维度 | v2 审计（2026-11-09） | 本文（half_year，2026-11-12） |
|---|---|---|
| 审计对象 | expanding 协议，HEAD `c84abfe` | half_year 协议，main `d426647` |
| 折数覆盖 | 审计时只有 F1/F2 训练完成，其余仅核代码 | **十折全产物**逐折核验（含缓存逐字节） |
| context 标签 | 代码路径 | **20 帧实测 `ctx_labels==0`** |
| 训练/验证/测试窗 | 代码路径 | **10 折产物窗口实测** |
| 跨协议 val/test 一致 | 不适用（只有一套协议） | **代码断言 + 产物 + val 缓存逐字节三层** |
| 源数据 PIT / IO 追踪 | 未覆盖 | **同样未覆盖** |
| ST / 行业 PIT / 税务 | 未解除 | **未解除** |

两文结论不互相替代，且**均不构成通用因果证明**：v2 审计在**其声明的代码路径 / 既有产物 / 缓存审查范围内未发现**
expanding 链路的泄漏；本文在同一范围内**未发现** half_year 派生引入新的泄漏（且训练窗内数据与 expanding 逐位相同）。
源数据 PIT、运行时 IO 追踪、`context_limit_for` 选行的独立重算**均未覆盖**，故不作「已证明无泄漏」的宣告。
