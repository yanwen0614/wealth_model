# 交易状态门禁：history_status 供应方契约与 2013–2020 缺失影响

审计时间：2026-11-05。数据源 `Z:/dev/quant_data_dev.db`（SQLite，全程 `mode=ro` +
`PRAGMA query_only=ON`），代码源 `D:/code/quant`（与 `D:/code/cnn_full_20260905/quant` 同源）。
本轮不改 quant 仓、不改 `data/`/`training/`/`config/`，临时脚本在 `tmp/gate/`。

> **复现状态说明**：`tmp/gate/` 下的探针脚本（`probe_gate_real.py`、`smoke_ctx_gate.py` 等）
> **未保留**（`tmp/` 不入库），目录当前不存在。下文对 `tmp/gate/*` 的路径引用是当时的记录，
> 不构成当前可执行的复现入口；审计方法与数值结论仍是有效记录。

## 1. 结论摘要

| 问题 | 结论 |
|---|---|
| `history_status` 业务语义 | **异常事件子集 + per-code touch 水位**，不是逐日全市场快照 |
| 能否重建全市场面板 | **不能**（现有 DB 内不含逐日全量；本地 HDF 缓存只覆盖 190 只） |
| 门禁策略 | roster 降级为**显式假设**：`state_coverage="assumed_closed_world"` / `st_verification="unverifiable"` / `formal_acceptance="hypothesis_only"`；不断言正式执行验收 |
| 2013–2020 状态缺失 | 对 F1–F8 验收判据**无直接影响**（交易期从 2021-10 起）；对训练特征**无影响**（训练特征不含 ST/停牌状态）；仅影响 F1 前置 400 日名册窗口的假设厚度 |

## 2. 供应方契约（代码证据）

### 2.1 写入路径

- `quant/src/core/data_fetcher/history_status.py:30-34` 注释：**「事件表语义：API 对每只在市
  股票每天返回完整状态行，无事件股票被 abnormal_mask 整码过滤是"确认无事件"而非失败」**。
- `history_status.py:162-192`：`abnormal_mask = 是否ST==1 | 是否除权除息==1 | 是否退市风险警示==1 |
  是否停牌==1 | 涨停幅度 not in {0.1,0.2,0.05}`。只有命中该掩码的**行**才落库；全码被过滤时返回
  空 DataFrame（`_keep_empty_in_results=True`），交给 touch 机制。
- `history_status.py:174-180`：`masked.empty` → `_build_no_event_result(data)`，即「确认无事件」。
  全码无事件时**一行都不写**，只留下游 touch 行。
- `quant/src/core/data_storage/history_status_storage.py:12-23`：touch 行五标志**硬编码 0**
  （`是否ST/是否除权除息/是否退市风险警示/是否停牌/是否暂停上市`），`涨停幅度`/`跌停幅度`
  取 API 当日真实值。
- `quant/src/core/data_storage/touch_confirm_mixin.py:93-180`：`save_touch_rows` 对每个
  「确认无事件」码写 `(证券代码, end_date, 记录类型='touch')` 并 keep-latest 清理。
  形参只有 `end_date`，**不记录 begin_date、请求 ID、成功状态、响应行数**。
- `quant/alembic/versions/008_add_history_status_record_type.py:1-8`：明确
  「NULL=真实事件行 / touch=日更确认行」「history_status 是事件表：无事件股票无有效行可写，
  per-code 水位」。
- `quant/src/core/data_pipeline/data_update_pipeline/history_status_update_pipeline.py:36-47`：
  `_skip_tracker_record = True`，水位唯一可信源是 DB `MAX(交易日期)`（`update_tracker.db`
  对事件表恒判「已追平」）。

### 2.2 `记录类型='touch'` 是什么

日更增量路径的水位标记：让 `get_max_date_by_code` 推进到当日，使「增量跳过」条件生效，
避免每晚对无事件股全量重拉（`history_status_storage.py:44-52` docstring）。
touch 行不是状态观测：其五个状态标志是**硬编码 0**，不可解释为「当日非 ST」。

### 2.3 全 NULL 的 698,612 行

「全 NULL」指的是 `记录类型` 为 NULL，而非五个状态标志全空：实测

| 字段 | 行数 |
|---|---|
| `记录类型 IS NULL` | 698,612 |
| `记录类型='touch'` | 4,994 |
| `记录类型 IS NULL AND 是否ST=1` | 365,306 |
| `记录类型 IS NULL AND 是否ST=0` | 333,306 |

即 698,612 行是**真实事件行**（API 原始响应命中 abnormal_mask 的行），
`记录类型=NULL` 是「非 touch」的标记，不是数据缺失。

### 2.4 是否有别的字段/表能补全全市场状态

排查结果（均不能）：

- `stock_basic`：只有 `listdate/delistdate/is_listed`，无历史更名/ST 记录。
- `equity_structure`：只有股本变动与除权日，不含 ST/停牌。
- 本地 AmazingData HDF 缓存 `D:/code/quant/data/AmazingData_local_data/basedata/hist_stock_status/`：
  只有 **190 个** `.h5`，每码 1,467–2,919 行（列 `PRECLOSE/HIGH_LIMITED/LOW_LIMITED/
  PRICE_HIGH_LMT_RATE/PRICE_LOW_LMT_RATE/IS_ST_SEC/IS_SUSP_SEC/IS_WD_SEC/IS_XR_SEC`），
  最大日期集中在 2025-12-31（174/190），其余 16 只停在 2020–2025 各年。这是 SDK 的
  逐日完整快照，但**只有 190 只**，且已停止更新，不可作为全市场源。
- `Z:/dev/history_status` 与 `Z:/prd/history_status` 均为**空目录**。

## 3. 能否重建全市场面板

**不能。** 证据：

1. 事件子集覆盖率实测（code 宇宙取 F4 并集 4,422 只，日历取 `Z:/prd/kline_index/day`
   的 000300 交易日）：

| 折 | 交易日 | 请求 code-day | 库内真实行 | 覆盖率 |
|---|---|---|---|---|
| F1 | 119 | 526,218 | 55,521 | 10.6% |
| F2 | 124 | 548,328 | — | — |
| F8 | 126 | ~557,000 | ~58,000 | ~10.4% |
| F10（诊断） | 125 | 552,750 | 78,409 | 14.2% |

（完整数字见 `tmp/gate/probe_gate_real.py` 输出；表中 `库内真实行` 含 ST=1 与
非 ST 事件行，不含 touch。）

F5 真实上下文实测（`tmp/gate/smoke_ctx_gate.py`，4,993 只 × 111 交易日 =
554,223 code-day）：

| 桶 | code-day | 占比 |
|---|---|---|
| 观测 ST（库内 ST=1 行） | 8,927 | 1.6% |
| 观测非 ST（库内显式 ST=0 真实行） | 521 | 0.09% |
| **闭世界假设非 ST** | **544,775** | **98.3%** |

即 98.3% 的非 ST 判定来自闭世界假设，只有 1.7% 有库内正向证据。

2. 已有的 canonical state 面板（`staged_execution_input_snapshot_20261027_v1/
   task1_v3/data/canonical_state_v3.parquet`，1,033,541 行 / 4,422 只 / 247 日为
   **2020-12-31~2022-01-06 的 W1+W2 一次性 SDK 重采**）验证了「供应商确实能返回逐日
   全量」：每日横截面 3,939–4,422 只。但它只覆盖两个半年窗口，且**未回写 Z 库**
   （采集授权明确规定不回写）。用它做全期面板不成立。

3. 该面板与 DB 的交叉核验（同一 (code, day)）：

| 项 | 结果 |
|---|---|
| 面板 ST=1 而 DB 无行 | 0 |
| DB ST=1 而面板无行 | 17,667（全部在面板 code 宇宙之外，属生命周期/宇宙差异，非漏标） |
| 共同键 ST 冲突 | 10 条（DB 有、面板 `IS_ST_SEC=0`），0.03% 量级 |
| 停牌冲突 | 0 |

   说明 DB 的 ST 正向行与 SDK 逐日快照在交集上基本一致，但**这不能外推到缺行日**：
   缺行仍是「未查询」与「非 ST」不可区分。

4. 2013 起全市场每日面板需要约 5,000×3,300 ≈ 1,650 万 code-day；DB 只有 70 万行
   （4.2%）。**重建必须先补采并持久化逐日响应**，本轮不做（采集授权要求结果单独保存、
   不回写原库，且需联网回取授权）。

### 3.1 子集独立研究（(c) 项）的准入规则

若未来要用现有 190 只 HDF 缓存做独立子集研究：**只能按当时已知信息准入**——代码池必须
是「在开始日之前已上市、且状态源在窗口前已有连续水位」的固定名单，不得事后按
「整个窗口记录完整」筛股票（后者用未来信息决定样本，构成选择偏差）。

## 4. 2013–2020 状态缺失的实际影响（逐项）

| 用途 | 时间窗 | 是否受影响 | 依据 |
|---|---|---|---|
| 训练特征（`data/` / `training/`） | 2013-01~ | **否** | 默认特征 `P18+R16+N12+G6+mask+cs_16+mkt_11`（`data/schema.py`）不含 ST/停牌/涨跌停标志；`is_trading` 由 train parquet 的合成行提供，不读 `history_status` |
| 验收折交易期（F1–F8 test） | 2021-10~2025-09 | **否**（2013–2020 不含交易期） | `walkforward_folds.py:71-82`，F1 最早 test_start=2021-10-01 |
| 灰度折交易期（F9/F10 诊断） | 2025-10~2026-09 | **否** | 同上 |
| 名册前置历史（F1 的 400 日窗口） | 2020-08-27~ | **部分影响** | F1 roster 起点 2020-08-27；DB 该区间有 3,702/4,422 只出现过行。缺的是**覆盖率厚度**，不是「2013 才有」 |
| 停牌状态派生（`market_state`） | 全期 | **否**（不依赖 history_status） | `raw_execution_states._state_for` 用原始 K 线有无 bar 判停牌；`history_status.suspended_days` 只用于「停牌标志与 bar 冲突」计数 |
| 涨跌停网格（`limit_up/limit_down`） | 全期 | **否**（不依赖 history_status 幅度） | 按代码板块默认带 + 原始前收推价（`market.py:_market_and_pct`）；ST 5% 带宽依赖 ST 标志，属门禁假设的一部分 |
| 选股宇宙 | 2013-01~ | **否** | 宇宙来自 train parquet 的 code×date（`is_trading` 合成行），与状态表无关 |
| 公司行动（除权参考价） | 全期 | **否** | 来自 `forward_factor` 观测跳变 + `dividend` 表 |

**结论**：2013–2020 的 `history_status` 缺失**不直接阻塞任何验收项**。它是「训练起点早于状态源起点」这一事实，不影响训练输入（特征无该列）、不影响
F1–F8 交易期（2021-10 起）、也不影响停牌/涨跌停的本地派生路径。真正的门禁问题
不是 2013 缺失，而是 **2021 之后的状态覆盖仍然只有 ~10%**——这是 roster 必须降级
为假设的原因。

F2 跨 2022-04-01 至 2022-09-30，同样在状态源覆盖范围内（无 2013 依赖）。
若未来把交易期提前到 2014 之前（与数据源下限冲突，实际不可行）或改用 ST/停牌作为
特征，则必须重新评估此项。

## 5. 门禁实现与输出字段

### 5.1 代码改动

- `backtest/cnn_adapter/ca/raw_execution_states.py`
  - `StRoster` 新增 `requested_codes` / `recorded_code_days` /
    `recorded_non_st_code_days` / `recorded_st_code_days` /
    `recorded_days`（正向证据集合）与 `has_positive_evidence(code, day)`。
  - `load_st_roster` 读 `记录类型`（旧库/夹具缺列时按「全为真实行」降级，但那样也
    不会把 touch 误当证据——因为该列不存在时不存在 touch 行）。
    **只有 `记录类型 IS NULL` 的真实事件行**才计入非 ST 正向证据；touch 行不计。
  - `RawExecutionStateLookup._state_for` 把「ST=0 且 known」拆成
    `st_observed_non_st`（有正向证据）与 `st_assumed_non_st`（闭世界假设）。
  - `diagnose()` 新增 `states_gate`：
    `state_coverage` / `st_verification` / `formal_acceptance` / `gate_reason` /
    `observed_non_st_code_days` / `assumed_non_st_code_days` / `blocking`；
    `roster` 段新增覆盖率字段与 `coverage_interpretation`。
- `scripts/research/walkforward_eval.py`
  - `build_fold_execution_context` 把 `states_gate` 与
    `state_coverage/st_verification/formal_acceptance` 写入 `execution` 段。
  - `backtest_fold` 在 `backtest.json` 顶层写 `formal_acceptance` / `state_coverage` /
    `st_verification`。
  - `summarize` 新增顶层 `execution_gate`：`formal_execution_gate_passed` **恒为
    False**，附 `unverifiable_folds` 与说明；终端打印该门禁。
- `scripts/research/walkforward_continuous.py`：`continuous_account.json` 写同样的
  顶层字段与 `states_gate`；终端打印。
- `scripts/research/walkforward_actions.py`：`diagnostics` 新增
  `status_source_semantics="sparse_event_subset_plus_touch_watermark"` 与
  `status_missing_row_meaning`。

### 5.2 字段变化（backtest.json / summary.json）

新增（roster 路径）：

```json
{
  "formal_acceptance": "hypothesis_only",
  "state_coverage": "assumed_closed_world",
  "st_verification": "unverifiable",
  "execution": {
    "states_gate": {
      "st_policy": "roster",
      "state_coverage": "assumed_closed_world",
      "st_verification": "unverifiable",
      "formal_acceptance": "hypothesis_only",
      "gate_reason": "…",
      "observed_st_code_days": 8927,
      "observed_non_st_code_days": 521,
      "assumed_non_st_code_days": 544775,
      "touched_observed_non_st_code_days": 0,
      "touched_assumed_non_st_code_days": 0,
      "blocking": true
    },
    "roster": { "requested_codes": 4422, "recorded_code_days": 55521,
                "recorded_non_st_code_days": 8210, "recorded_st_code_days": 47311, … }
  }
}
```

`summary.json` 新增顶层 `execution_gate`（`formal_execution_gate_passed: false`）。
旧 `backtest.json`（无这些字段）在汇总时被判为 `unknown`，不追认为正式验收。

strict 分支保持 `st_known=False` 原样传给 core，门禁标为
`state_coverage="sparse_event_subset"` / `formal_acceptance="blocked_by_unknown_state"`。

## 6. 测试与静态检查

- `tests/unit/backtest/test_raw_execution_states.py`：13 → 16 项，新增
  `test_roster_records_positive_evidence_separately`、
  `test_touch_rows_are_not_non_st_evidence`、`StateGateTest`（3 项：roster 假设口径 /
  strict unknown 阻塞 / 覆盖率披露）。
- `tests/unit/scripts/test_walkforward_state_gate.py`：新增 4 项，
  覆盖 `_execution_gate` 的 roster / 旧产物 / 混合折 / note 文本。
- `ruff check .`：零告警。
- 相邻测试齐跑（130 项）：`test_raw_execution_states` /
  `test_walkforward_state_gate` / `test_walkforward_actions` /
  `test_walkforward_continuous` / `test_walkforward_period` /
  `test_walkforward_folds` / `test_staged_candidate_runner` /
  `test_staged_production_inputs` / `test_raw_market_provider` 全 OK；
  `tests/unit/scripts` 全目录 150 项 OK。
- 已知非引擎错误：`tests/unit/backtest` 全目录仍有 `test_prefix_attestor` /
  `test_prefix_ledger_verifier` 两项 SHA pin 不符（AGENTS.md 明令**故意保留**，
  与本轮改动无关）。

## 7. 遗留问题

1. **全市场逐日状态面板仍缺**：DB 覆盖 ~10%，190 只 HDF 缓存到 2025-12-31 且不再更新。
   要解除正式执行门禁，必须补采并**持久化**逐日响应（含 `(code, requested_start,
   requested_end, 成功/失败, 响应行数)` 的覆盖清单），本轮不做。
2. **DB 与 SDK 快照存在 10 条 ST 冲突**（0.03%）：交集上停牌列完全一致，ST 列
   有历史累积差异。任何「从 DB 复算状态」的方案都要预期这一残余差异。
3. **`000056.SZ` 的 ST 记录口径不一致**：DB 2014 年 58 个 ST 日（连续段），
   SDK HDF 仅 2 个（2014-01-16、01-27）。两者不同源，说明 DB 的历史累积值与
   当前 SDK 重采可以不一致；不是本次门禁的阻塞项，但不得用任一方单独宣称「完整」。
4. **`是否暂停上市` 为人工维护列**（13 只硬编码区间），API 无此字段，不可当官方状态。
5. **F1 的前置名册窗口（2020-08-27 起）覆盖率 3,702/4,422 只**：这是 roster 假设在
   前置期的厚度问题，已由 `recorded_code_days` 与 `recorded_code_day_coverage` 披露。
6. **旧 `backtest.json` 无门禁字段**：汇总时按 `unknown` 处理并列入
   `unverifiable_folds`，不得追认为正式验收；需要产新基线时必须重跑回测。
