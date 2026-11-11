# v2 折集 × half_year 训练协议：可跑能力方案与 dry-run 证据（2026-11-11）

> 范围：本文件只交付「协议可跑 + 全路径身份一致」的代码能力与 dry-run 证据。
> **不启动训练、不产出任何收益数值、不改动既有冻结产物。**
> 训练与验收是后续独立步骤（§7）。

## 1. 缺口陈述

用户 objective 验收标准第 3 条要求滚动验证的训练窗是**半年**：每折「用半年的数据做
early stop，然后用半年的数据做测试」。现状与代码层硬限制：

- **D0**（`fold_set=d0` + `--train_protocol half_year`）：训练窗恰半年，已跑，联合 5/8（8 折）。
- **v2**（`fold_set=v2`）：`train_start` 硬固定 `2015-07-01`，训练窗 4.75~9.25 年（expanding；
  最短 F1 = `2015-07-01~2020-03-31`，见 `logs/walkforward_v2/F1/run_s42/run_identity.json`
  的 `train_window`；最长 F10 = `2015-07-01~2024-09-30`）。
  联合 6/10 出自 **expanding** 协议，**不满足** objective 的半年训练要求。
- 代码层硬限制（基线 `4e5fe44`）：`scripts/research/walkforward_folds_v2.py` L47
  注释「v2 训练窗恒为 expanding，因此协议固定，不接受 half_year 派生」；
  `scripts/research/walkforward_train.py` L385-390 对 `fold_set=="v2"` 且
  `protocol!="expanding"` 直接 `raise ValueError`。此外：`FOLDS_V2` 常量的 `train_start` 全部写死 `TRAIN_START_V2`，
  `validate_folds_v2()` 断言 `train_start == TRAIN_START_V2`；
  `walkforward_train.train_fold` 用 `get_fold_v2(fold.name)` 做期望值断言，
  `main` 用 `folds_v2()` 派生折表；`walkforward_eval` / `walkforward_fullcalendar` /
  `walkforward_continuous` / `v2_pipeline` / `walkforward_sample_counts` 的
  `_resolve_fold` / `resolve_fold_set` / `resolve_folds` 也一律取 v2 折表原对象，
  且默认产物根与 expanding 共用。因此 v2 折集**没有任何** half_year 派生路径。

**因此**：在 v2 十折 × half_year 上**没有任何**已跑结果；本方案补齐该派生路径与
全路径身份一致性（§3），使协议可跑。

## 2. 逐折窗口对照表（实测 dry-run 输出）

`train_start` 由 `scripts.research.walkforward_folds.half_year_train_start(train_end)`
派生（复用 D0 同一实现）；`train_end` / `val` / `test` 与 v2-expanding **逐位相同**。

| 折 | 训练窗（expanding） | 训练窗（half_year） | val（两协议相同） | test（两协议相同） |
|---|---|---|---|---|
| F1 | 2015-07-01~2020-03-31 | 2019-10-01~2020-03-31 | 2020-04-01~2020-09-30 | 2020-10-01~2021-03-31 |
| F2 | 2015-07-01~2020-09-30 | 2020-04-01~2020-09-30 | 2020-10-01~2021-03-31 | 2021-04-01~2021-09-30 |
| F3 | 2015-07-01~2021-03-31 | 2020-10-01~2021-03-31 | 2021-04-01~2021-09-30 | 2021-10-01~2022-03-31 |
| F4 | 2015-07-01~2021-09-30 | 2021-04-01~2021-09-30 | 2021-10-01~2022-03-31 | 2022-04-01~2022-09-30 |
| F5 | 2015-07-01~2022-03-31 | 2021-10-01~2022-03-31 | 2022-04-01~2022-09-30 | 2022-10-01~2023-03-31 |
| F6 | 2015-07-01~2022-09-30 | 2022-04-01~2022-09-30 | 2022-10-01~2023-03-31 | 2023-04-01~2023-09-30 |
| F7 | 2015-07-01~2023-03-31 | 2022-10-01~2023-03-31 | 2023-04-01~2023-09-30 | 2023-10-01~2024-03-31 |
| F8 | 2015-07-01~2023-09-30 | 2023-04-01~2023-09-30 | 2023-10-01~2024-03-31 | 2024-04-01~2024-09-30 |
| F9 | 2015-07-01~2024-03-31 | 2023-10-01~2024-03-31 | 2024-04-01~2024-09-30 | 2024-10-01~2025-03-31 |
| F10 | 2015-07-01~2024-09-30 | 2024-04-01~2024-09-30 | 2024-10-01~2025-03-31 | 2025-04-01~2025-09-30 |

test 窗拼接仍覆盖 `2020-10-01~2025-09-30`（两两不重叠、首尾相接），10 折全部为验收折，
阈值 8/10 —— 与 expanding 一致。

### 2.1 F1 / F10 dry-run 原文

`walkforward_train --fold F1 --fold-set v2 --train_protocol half_year --dry-run`：

```
[F1] fold_set=v2 protocol=half_year train 2019-10-01~2020-03-31 | val 2020-04-01~2020-09-30 | test 2020-10-01~2021-03-31（不读取）
  run_dir=logs\walkforward_v2_halfyear\F1\run_s42
[dry-run F1] 实测训练窗口: 下采样前 375,645 → 下采样后 375,645 (cap=250, 触发=False, 达上限股数=0), 每股均值(前)=105.9, 保留股票=3546, 跳过=68
```

`walkforward_train --fold F10 --fold-set v2 --train_protocol half_year --dry-run`：

```
[F10] fold_set=v2 protocol=half_year train 2024-04-01~2024-09-30 | val 2024-10-01~2025-03-31 | test 2025-04-01~2025-09-30（不读取）
  run_dir=logs\walkforward_v2_halfyear\F10\run_s42
[dry-run F10] 实测训练窗口: 下采样前 562,461 → 下采样后 562,461 (cap=250, 触发=False, 达上限股数=0), 每股均值(前)=111.6, 保留股票=5042, 跳过=33
```

校验点（均已实测）：
- `half_year_train_start("2020-03-31") == "2019-10-01"`（F1）；
- `half_year_train_start("2024-09-30") == "2024-04-01"`（F10）；
- val/test 与 v2-expanding 逐位相同（§2 表两列完全一致）；
- 落盘根为 `logs/walkforward_v2_halfyear`（非既有 `logs/walkforward_v2`）。

### 2.2 expanding 零漂移（逐字对比）

同一命令 `--fold F1 --fold-set v2 --train_protocol expanding --dry-run` 在改动前的
基线提交（`4e5fe44`，独立 detached worktree）与改动后的分支上各跑一次，
输出**逐字节相同**（SHA256 均为 `4E70C85B056AF2E9F723B3B187BEE3AC26C2599A917481490A3515FBC7094893`）：

```
[F1] fold_set=v2 protocol=expanding train 2015-07-01~2020-03-31 | val 2020-04-01~2020-09-30 | test 2020-10-01~2021-03-31（不读取）
  run_dir=logs\walkforward_v2\F1\run_s42
[dry-run F1] 实测训练窗口: 下采样前 3,286,831 → 下采样后 858,750 (cap=250, 触发=True, 达上限股数=3357), 每股均值(前)=925.6, 保留股票=3551, 跳过=63
```

`--fold-set d0 --train_protocol half_year --dry-run` 同样逐字节相同（`d0 IDENTICAL`）。

## 3. 改动清单（9 处路径）

| # | 文件 | 位置 | 改法 |
|---|---|---|---|
| 1 | `scripts/research/walkforward_folds_v2.py` | L42/L53-63 附近 | **不改** `TRAIN_START_V2` 与 `FOLDS_V2` 常量；新增 `fold_v2_for_protocol` / `folds_v2_for_protocol` / `get_fold_v2_for_protocol`，`expanding` 时**原样返回同一对象**，`half_year` 用 `replace(fold, train_start=half_year_train_start(train_end))` |
| 2 | 同上 | `validate_folds_v2` 拆分 | 抽出协议无关的 `_validate_v2_windows`（段序 + test 首尾相接 + 覆盖端点）；`validate_folds_v2` 保留 expanding 断言；新增 `validate_folds_v2_for_protocol(folds, protocol)`：校验 `train_start` 与协议一致、折名集合 == `FOLD_NAMES_V2`、`train_end/val/test` 与 `FOLDS_V2` 同折逐位相同，再跑窗口自洽检查 |
| 3 | `scripts/research/walkforward_train.py` | L387（`train_fold` 一致性断言） | 去掉 v2 的 expanding 硬拒绝，改用 `get_fold_v2_for_protocol(fold.name, protocol)` 做期望值断言 |
| 4 | 同上 | L645-655（`main` 折派生） | 改为 `validate_folds_v2_for_protocol(folds_v2_for_protocol(protocol), protocol)` + `folds_v2_for_protocol(protocol)` / `get_fold_v2_for_protocol`；新增 `resolve_out_root(fold_set, protocol, out_root)` 与 `HALF_YEAR_OUT_ROOT_BY_FOLD_SET`，默认根按协议解析 |
| 5 | `scripts/research/walkforward_eval.py` | `_resolve_fold` / `_resolve_out_root` / `evaluate_fold` / `backtest_fold` / `summarize` / CLI | `_resolve_fold`、`_resolve_out_root` 增加 `train_protocol`；`expanding` 走原路径（`get_fold` / `get_fold_v2_for_protocol(..., "expanding")` 返回原对象）；`half_year` 默认根 `logs/walkforward_v2_halfyear`；新增 `--train_protocol`；非 expanding 时在 `backtest.json` 追加 `train_protocol` 字段 |
| 6 | `scripts/research/walkforward_fullcalendar.py` | `_resolve_fold` / `resolve_roots` / `run_fold` / `revalidate_fold` / CLI | 同上；新增 `HALF_YEAR_OUT_ROOT_BY_FOLD_SET` / `HALF_YEAR_OLD_ROOT_BY_FOLD_SET`（`logs/walkforward_v2_halfyear_fullcalendar` / `logs/walkforward_v2_halfyear`）；新增 `--train_protocol` |
| 7 | `scripts/research/walkforward_continuous.py` | `resolve_fold_set` / `resolve_out_root` / `continuous_account` / CLI | `resolve_fold_set(fold_set, protocol)` 用 `folds_v2_for_protocol`；新增 `resolve_out_root` 与 `HALF_YEAR_OUT_BY_FOLD_SET`（`logs/walkforward_v2_halfyear_continuous_fullcalendar`）；新增 `--train_protocol`；非 expanding 时 payload 追加 `train_protocol` |
| 8 | `scripts/research/v2_pipeline.py` | 新增 `HALF_YEAR_ROOTS` / `resolve_roots` / `_check_protocol`；各阶段 `run_*` 与 CLI | 所有阶段接受 `train_protocol`；折名校验统一走 `validate_folds_v2_for_protocol(folds_v2_for_protocol(protocol), protocol)`；`expanding` 时各根解析为原默认值（`walkforward_v2*`），`half_year` 时整体切到 `walkforward_v2_halfyear*`；子命令下发的命令行显式带 `--train_protocol` |
| 9 | `scripts/research/walkforward_sample_counts.py` | `resolve_folds` / `--fold-set` help | `v2` 折表改走 `folds_v2_for_protocol(protocol)`（原先忽略 `--protocol`） |

### 3.1 `run_identity.json` 身份一致性

`train_fold` 的 identity 段（`walkforward_train.py` L601-636）本就写
`fold_set` / `train_protocol` / `fold.as_dict()` / `train_window` / `val_window` / `test_window`，
这些值全部来自**派生后的** `fold` 与 `opts.train_protocol`，因此 half_year 下写出的就是
真实半年窗，不会出现「写 expanding 却带半年窗」。`train_fold` 的一致性断言
（第 3 项改动）在写盘前先拒绝任何「协议名与窗口不符」的组合。

## 4. 兼容性论证

1. **不改常量**：`FOLDS_V2` 与 `TRAIN_START_V2` 一字未改，`folds_v2()` 仍返回 `FOLDS_V2` 本身。
2. **expanding 原样返回同一对象**：`folds_v2_for_protocol("expanding") is FOLDS_V2`、
   `fold_v2_for_protocol(fold, "expanding") is fold`（单测断言 `assertIs`），因此
   不存在 `replace()` 造成的字段或对象身份漂移。
3. **默认根不变**：`resolve_out_root` / `_resolve_out_root` / `resolve_roots` /
   `resolve_roots(v2_pipeline)` 在 `expanding`（及 `d0` 任意协议）下返回改动前的原字符串。
4. **新增字段只在非 expanding 时追加**：`backtest.json` 的 `train_protocol`、
   `continuous_account.json` 的 `train_protocol`、`train_progress.json` 的
   `train_protocol` 均为条件写入，expanding 产物字节结构不变。
5. **逐字证据**：§2.2 的 expanding / d0 dry-run 输出在基线与分支上 SHA256 相同。
6. **既有单测全绿**：`tests/unit/scripts` 426 项 OK（含 `test_walkforward_folds_v2`、
   `test_walkforward_folds`、`test_walkforward_continuous`、`test_v2_pipeline`、
   `test_walkforward_eval`、`test_walkforward_sample_counts`）。
7. **唯一需要更新的既有断言**：`test_walkforward_sample_counts` 中原先假设「v2 忽略
   `--protocol`」，现按新语义拆成 expanding / half_year 两条断言（原 expanding 断言保留）。

## 5. 不覆盖既有产物：新 out-root 命名与理由

| 阶段 | expanding（不变） | half_year（新增） |
|---|---|---|
| train | `logs/walkforward_v2` | `logs/walkforward_v2_halfyear` |
| infer | `logs/walkforward_v2_fullcalendar` | `logs/walkforward_v2_halfyear_fullcalendar` |
| backtest | `logs/walkforward_v2_fullcalendar_bt` | `logs/walkforward_v2_halfyear_fullcalendar_bt` |
| backtest（ST） | `..._bt_stfilter` | `logs/walkforward_v2_halfyear_fullcalendar_bt_stfilter` |
| continuous | `logs/walkforward_v2_continuous_fullcalendar` | `logs/walkforward_v2_halfyear_continuous_fullcalendar` |
| neighborhood | `logs/walkforward_v2_neighborhood` | `logs/walkforward_v2_halfyear_neighborhood` |

命名规则是「在既有 v2 根名中插入 `_halfyear`」，保证：①目录名直接读出折集与协议；
②不与任何既有 `logs/walkforward_v2*` 目录前缀重合（`walkforward_v2_halfyear` 是独立目录，
不是 `walkforward_v2` 的子目录）；③`d0` 与 `walkforward_d0*` 冻结前缀完全不受影响。
`run_fingerprint.FROZEN_PATH_PREFIXES` 只覆盖 `logs/walkforward_d0*` 与 `logs/KEEP`，
新目录不在冻结清单内，但仍通过「独立根」避免误写既有 v2 产物。

## 6. 未做的事（明确边界）

- **未启动任何训练**：只跑 `--dry-run`（不建 dataloader、不写 `run_identity.json`、
  不生成 `best_model.pth`）。
- **未产出任何收益数值**：本文档不含任何回测/判据数字。
- **未改动既有冻结产物**：`logs/walkforward_v2*`、`logs/walkforward_d0*`、
  `logs/KEEP` 一字未写；`FOLDS_V2` / `TRAIN_START_V2` 常量未改。
- **未做**：cap 选择在 half_year 下的重跑、`v2_cap_selection.json` 的协议绑定、
  十折 half_year 的实际训练/推理/回测/汇总。
- **不主张**：本方案**不**代表「已满足半年训练验收」。它只让 v2 十折在 half_year
  协议下**可派生、可训练、可推理、可评估，且全路径身份一致**。

## 7. 何时该做训练

**待用户确认**后由主执行排期。粗量级：10 折 × 约 80–200 min/折（参考 v2 expanding
实测训练时长；half_year 训练窗短于 expanding，样本量见 §2.1：F1 375,645 / F10 562,461
窗口，cap=250 均未触发，因此单折耗时预计低于 expanding 的 cap 触发折）。

训练顺序建议（不改既有产物、可分阶段验收）：

```powershell
# 1) 训练（显式 half_year，落独立根）
D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m scripts.research.v2_pipeline `
    train --cap <选定值> --train_protocol half_year
# 2) 推理 → 3) 回测 → 4) 连续账户 → 5) 邻域 → 6) 汇总（全部带 --train_protocol half_year）
```

> 训练前须先确认 cap：half_year 下 F1 训练窗显著短于 expanding，原
> `logs/v2_cap_selection.json`（expanding 口径）**不可直接沿用**，需按预注册 §4.4
> 在 half_year 上重新选参或显式 `--cap` 并在结果中声明口径来源。

## 8. 验证命令与结果（本轮实测）

```
# 新增单测（25 项）
python -m unittest tests.unit.scripts.test_walkforward_folds_v2_halfyear -q   → OK

# 既有相关单测（153 项：folds_v2/folds/continuous/v2_pipeline/eval/sample_counts/新增）
python -m unittest tests.unit.scripts.test_walkforward_folds_v2 ... -q        → OK

# 整个 tests/unit/scripts 目录（426 项）
python -m unittest discover -s tests/unit/scripts -t . -q                     → OK

# 静态检查
python -m ruff check .                                                        → All checks passed!
```

## 附录：身份 fail-closed 校验

### 缺口

`expanding` 与 `half_year` 的折表 `val`/`test` 窗完全相同，只有 `train_start` 不同。
评估、回测、汇总只消费 `test` 窗，因此**协议漏传时程序照常跑通**，却把 half_year
产物按 expanding 折表解释（或反之）：`F1` 的 `train_start` 会被误报成 `2015-07-01`
（真实 `2019-10-01`），且不报错。写路径同样只有「默认值隔离」，显式 `--out-root`
无条件放行，可跨协议覆盖既有 `run_identity.json`。

### 修复后的行为

新增 `scripts/research/protocol_identity.py`，把两类缺口都改为显式报错：

| 函数 | 作用 |
|---|---|
| `assert_out_root_writable(root, protocol, *, expanding_root=None)` | 写入前：拒绝 half_year 写该折集的默认 expanding 根、拒绝 expanding 写 half_year 根 |
| `assert_run_dir_identity(run_dir, protocol, *, fold_set=None)` | 写入前：既有 run 目录非空但缺身份 → raise；身份协议不符 → raise；空/不存在 → 允许 |
| `assert_protocol_matches_artifact(path, protocol, *, fold_set=None)` | 读：请求协议必须与产物身份一致 |
| `assert_protocol_matches_run_identity(path, protocol, *, fold_set=None)` | 读：以 `run_identity.json` 为权威训练身份源 |
| `assert_fold_artifact_protocol(path, protocol, *, run_identity_path=None, fold_set=None)` | 折级产物：优先用权威 `run_identity.json`，其次用产物自身折窗 |
| `assert_continuous_artifact_protocol(path, protocol, *, preds_root=None, fold_set=None)` | 连续账户：显式字段 → 源预测溯源 → 已知历史 expanding 根兼容 |
| `assert_preds_meta_protocol(meta, protocol, *, train_root=None, fold_set=None)` | 推理产物：新 meta 自带身份；旧 meta 按 `checkpoint`/`train_root` 定位 `run_identity.json` |
| `build_training_provenance(...)` | 新产物写入的溯源块（协议 + 三窗 + 源 identity 路径与 sha256） |

### 身份溯源优先级（不做自证循环）

1. **权威源**：`run_identity.json` 的 `train_protocol` + `fold` + `train_window`。
   实测两套历史产物都带 `train_protocol`（v2 expanding `expanding`、D0 `half_year`）。
2. **折窗反推**（字段缺失时）：`fold.train_start == half_year_train_start(train_end)`
   → `half_year`；`== 该折集 expanding 起点`（v2 `2015-07-01`、d0 `2013-01-01`）
   → `expanding`。只看窗口内容，不看目录名。
3. **已知历史 expanding 根 + 无任何身份字段**：仅在请求 `expanding` 时作为显式兼容
   凭据（不是「缺字段 = expanding」的默认）。
4. 其余（未知目录、无法溯源、窗口既不匹配 expanding 也不匹配 half_year）→ **raise**。

`backtest.json` 的 `train_protocol` 是 CLI 写入的自描述，**不单独作为历史产物凭据**：
它必须与同一文件里的 `fold` 窗口自洽，否则按「身份自相矛盾」拒绝。

### 接入点

- `walkforward_train.py`：`train_fold` 在 `mkdir` / 覆盖 `run_identity.json` **之前**
  调 `assert_out_root_writable` + `assert_run_dir_identity`（dry-run 同样先检查）。
- `v2_pipeline.py`：`resolve_roots`（逐阶段根级）、`run_train`/`run_infer`/
  `run_backtest`/`run_neighborhood`/`run_continuous` 的 existing-file 跳过分支、
  `stage_status`、`_verify_continuous`。
- `walkforward_eval.py`：`evaluate_fold`（显式 checkpoint / out-root / 既有 meta）、
  `backtest_fold`（显式 `--preds` / 既有 backtest/meta）、`summarize`。
- `walkforward_fullcalendar.py`：`run_fold` 与 `revalidate_fold`。
- `walkforward_continuous.py`：写入前根级 + 既有产物 + 各折 `preds_meta` 溯源。

### 测试覆盖

`tests/unit/scripts/test_protocol_identity.py`（23 项）+ 
`test_walkforward_folds_v2_halfyear.py::TestOutRootRejection`（9 项）+ 
`test_walkforward_sample_counts.py` 报告标签（3 项），覆盖：

1. `half_year` 请求 + `half_year` 产物 → 通过；
2. 默认 `expanding` 请求 + `half_year` 产物 → raise（信息含两者与路径）；
3. `expanding` 请求 + 既有 expanding 产物（无字段）→ 通过；
4. `half_year` 请求 + expanding 产物 → raise；
5. 目录名含 halfyear + `expanding` 请求 → raise；
6. 产物目录不存在/为空 → 不校验、不 raise；
7. `half_year` 写历史 expanding 根 → raise；`expanding` 写 half_year 根 → raise；
8. 非空无身份 run 目录 → raise；空/不存在 run 目录 → 允许；
9. `expanding` 写历史 expanding 根、`half_year` 写 half_year 根 → 允许。

### expanding 零漂移论证

- 既有 expanding 产物**不写** `train_protocol` 字段（保持既有字节结构），读取时按
  `fold` 窗口反推为 `expanding`，与请求默认值一致 → 不新增任何错误。
- 唯一新增 raise 的情形是「请求 `expanding` 但产物明确是 `half_year`」，或
  「请求协议与产物身份相互矛盾/无法溯源」。
- 既有 expanding 根（`logs/walkforward*` 非 halfyear）在 `expanding` 下仍可正常写入。
- 本修复**不改变任何既有 expanding 产物**，只让「协议与产物不符」的情形报错。
