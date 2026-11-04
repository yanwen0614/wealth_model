# A 工作包：实验输入资产盘点（2026-11-05）

> 对应 `NEXT_EXPERIMENT_PLAN.md` §3（A）。
> 本文只登记「现在有什么、什么丢了、什么还待验」，不做收益判断。

---

## 0. 结论

| 项 | 状态 |
|---|---|
| T+1 训练数据 | ✅ 可用，指纹已记录 |
| 原始 K 线（市值用） | ✅ 可用 |
| 索引/基准 | ✅ 可用（两套，至 2026-10-19 / 2026-09-30） |
| 财务/两融/行业源库 | ✅ 可用，但**股本 PIT 有缺陷**（见 §4） |
| **T+1 轮 checkpoint** | ❌ **全部丢失**（wt-r worktree 已删） |
| **T+1 轮 preds.npz** | ❌ **全部丢失** |
| **T+1 轮 epoch 指标** | ❌ **全部丢失**（仅报告保留数字） |
| 旧 F60 轮产物 | ⚠️ 存在但**数据含前视，不可用** |
| D 基线 | ❌ **需重训**，不能靠报告数字代替 |

---

## 1. 代码与依赖指纹

| 仓库 | commit | 说明 |
|---|---|---|
| cnn | `ee12c51` | 本文档提交前 |
| quant | `333b65f` | 财务 T+1 生效修复 |
| backtest-core | `1f0c83f` | wheel 0.1.1，含 `stop_after_close` |

| 依赖 | 版本 |
|---|---|
| Python | 3.12.13 |
| torch | 2.12.0+cu130 |
| pyarrow | 25.0.1 |
| numpy | 2.5.2 |
| pandas | 3.0.5 |

硬件：i7-10700 8C16T / 15.9GB RAM / RTX 3070 8GB。**RAM 是硬约束**，`num_workers=4` 时可用内存可能降到 42MB（见 `perf_profile_20261104.md`）。

---

## 2. 数据文件

| 用途 | 路径 | 大小 | 指纹 |
|---|---|---|---|
| 训练数据（T+1） | `Z:/dev/train_data_t1/train_data_v1_F60-0f3a9834_20130101-20260930_a47e233c2120.parquet` | 4.66 GB | sha256 `735A8FF8D2E19AF3…`，mtime 2026-11-03 12:19 |
| 源数据库 | `Z:/dev/quant_data_dev.db` | 5.04 GB | sha256 `027B77BA2F7EC8BE…`，mtime 2026-11-02 13:31 |
| 原始 K 线 | `Z:/dev/kline/day/` | 5,215 文件 | 每股一个 parquet |
| 复权 K 线 | `Z:/dev/kline_adj/day/` | — | 训练 parquet 的来源 |
| 指数（基准） | `Z:/prd/kline_index/day/` | 833 文件 | 至 **2026-10-19** |
| 指数（dev） | `Z:/dev/kline_index/day/` | 833 文件 | 至 2026-09-30 |

### 2.1 训练数据 schema

12,363,396 行 × 70 列，5,199 只股票。

| 列组 | 内容 |
|---|---|
| 标识 | `code`, `kline_time`, `is_trading` |
| OHLC | `open/high/low/close` = **后复权价** |
| 量额 | `volume`（真实股数）、`amount`（真实元，已还原）、`TOT_SHARE`（**万股**） |
| 因子 | 52 raw（P18+R16+N12+G6） |
| 两融 | 6 ts + 6 raw |

**无行业列**。行业需外接 §4。

---

## 3. 旧模型产物清单

### 3.1 T+1 轮（权威，但已丢失）

原路径 `wt-r/logs/walkforward_t1/`，**worktree 已删除**。

| 产物 | 状态 |
|---|---|
| `F1..F10/best_model.pth` | ❌ 丢失 |
| `F1..F10/preds.npz` | ❌ 丢失 |
| `F1..F10/epoch_metrics.json` | ❌ 丢失 |
| `F1..F10/backtest.json` | ❌ 丢失 |
| 结果数字 | ✅ 保留在 `docs/research/walkforward_t1_20261104.md` |
| Null B 置换结果 | ✅ 保留在同报告 |
| 全期汇总 | ✅ 保留 |

**报告数字不能补成 checkpoint/hash/逐笔证据，也不能作为新 D 基线的一行「复用结果」。**

已做的有界恢复检查（结论：结束，不再全盘搜索）：
- `D:/code/cnn_full_20260905/` 下无 `walkforward_t1` 目录
- `git worktree list` 仅 main / wt-w / wt-x，wt-r 已删
- 未在证据归档目录中发现该产物

### 3.2 旧 F60 轮（存在，但不可用）

`logs/walkforward/F1..F8/run_s42/` 完整，含 `best_model.pth`、`preds.npz`、`epoch_metrics.json`。

**不可用于 D 基线**：其训练数据 `Z:/test/train_data/...20260831_26c3db036a26.parquet` 的 13 个财务列含前视偏差（重述值早于公告日）。

可在 B/C 中作为**机制夹具**（不含收益判断），但不得充当 T+1 基线。

### 3.3 种子实验（可用）

`wt-w/logs/seed_robust/`：F5/F8 × seed {42,123,2024}，6 run 完整，`run_identity.json` 齐全（含 parquet size/mtime/row_count、git_head、train_script_sha256）。

**仅 2 折，不能代表 8 折。**

### 3.4 lr 实验（可用）

`wt-w/logs/seed_robust_lr/`：F5/s42/lr=1e-4，含 `best_model.pth`、`preds.npz`、`backtest.json`。

---

## 4. 已发现的输入缺陷（B 工作包待修）

### 4.1 股本 PIT（阻塞训练配置锁定）

`quant/scripts/export_training_data.py` `_shares_as_of_series`（约 L716）：

| 问题 | 代码表现 |
|---|---|
| 只按 `变动日期` 生效 | 未使用 `公告日期` |
| 首值反填 | `shares.bfill()` |
| 同日多条 | `drop_duplicates(keep='last')`，未明确版本可得性 |

**实测**（`equity_structure`，118,929 行）：

| 项 | 数值 |
|---|---|
| 公告晚于变动日的有效记录 | **57,956 / 118,465（48.9%）** |
| 滞后 1–2 天 | 11,203 |
| 滞后 71–72 天 | 3,592 |
| 最长滞后 | 50,106 天（异常值） |
| 公告日期为空 | 420 |

示例：`变动日期=20240630`，`公告日期=20240829` → 按变动日生效等于提前 2 个月。

**影响路径**：`TOT_SHARE` → 市值/换手 → `mkt_*` → 模型输入。

### 4.2 行业 PIT（已阻断，改 C 分支）

见 `industry_pit_audit_20261105.md`。2021 版新增行业被回溯到 1999 年且未在改版日剔除。

### 4.3 单位契约（需统一）

| 字段 | 单位 | 换算 |
|---|---|---|
| `close`（训练 parquet） | 元/股，**后复权** | 不可直接算市值 |
| `close`（raw kline） | 元/股，真实 | 市值用此 |
| `TOT_SHARE` | **万股** | × 10,000 → 股 |
| `amount`（训练 parquet） | 元 | 已还原，勿再除 |
| `amount`（raw kline） | 元 × 100,000 | ÷ 100,000 |
| `volume` | 待核（`amount/volume` 与价格比对确认） | — |

**市值公式**：`总市值(元) = raw_close × TOT_SHARE × 10000`

---

## 5. B/C 的输入契约

### 5.1 B 需要的输入

| 项 | 状态 |
|---|---|
| T+1 训练 parquet | ✅ |
| 原始 K 线 | ✅ |
| 股本事件（`equity_structure`） | ⚠️ 有，PIT 待修 |
| 交易日历 | ✅ `quant_data_dev.db` 的 `trade_calendar`（57,398 行，含 exchange） |
| 上市/退市状态 | ✅ `stock_basic`（5,415 行，含 `listdate` / `delistdate` / `is_listed`） |
| 财务三表 | ✅ `quant_data_dev.db`，已修 PIT + T+1 |
| 分红/除权 | ✅ `dividend`（121,033 行）；`equity_structure.除权日期`（113,245 条非空） |
| 交易状态 | ⚠️ `history_status`（703,606 行，5,415 只股票，含 ST/停牌/涨跌停幅度），**起始 2014-01-02**，缺 2013 |

**注意**：`Z:/dev/trade_calendar` 与 `Z:/dev/history_status` 是**空目录**；实际数据在 DB 表内，不要在文件系统找。

### 5.2 C 需要的输入

| 项 | 状态 |
|---|---|
| 原始价（复权前） | ✅ `Z:/dev/kline/day` |
| 费用参数 | 见 `backtest/` 与 core |
| 交易状态 | ⚠️ `history_status` 表可用（703,606 行，含 `是否ST`/`是否停牌`/`涨停幅度`/`跌停幅度`），但**只覆盖 2014-01-02 起**，缺 2013 全年 |
| 公司行动（除权除息） | ✅ `dividend` 121,033 行 + `equity_structure.除权日期` 113,245 条 |

---

## 6. 恢复检查记录（已结束）

| 检查项 | 结果 |
|---|---|
| `D:/code/cnn_full_20260905/**/walkforward_t1` | 无 |
| `git worktree list` | 仅 main / wt-w / wt-x |
| `D:/code/cnn_full_20260905/evidence_tmp_20261030/` | 未发现该产物 |
| `logs/KEEP/` | 未发现 |

**结论：T+1 产物不可恢复，D 基线需重训。** 不再做全盘搜索。

---

## 7. 下一步

按 `NEXT_EXPERIMENT_PLAN.md`：

1. ~~补齐 A 最小盘点~~（本文档）
2. **B/C 并行**，不启动 D 重训
3. B/C 返回后形成门禁表
4. 门禁通过 + 数据冻结后，D0 用**半年训练/半年 val/半年 test** 建新基线，先 seed42
5. **不在 B 修复前启动 D**——股本变更会改 `mkt_turnover`，宇宙修正会改 `cs_*`/`mkt_*`，可能导致新训练又失去输入身份
