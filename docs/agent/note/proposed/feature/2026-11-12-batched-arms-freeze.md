# Agent Note: 分批四臂（B/C/D）的冻结参数来源与新设计决策

Status: proposed — 分批粒度的**权威冻结来源不存在**，需在本 note 中作为新设计决策显式冻结后才能开跑

## Problem

用户要求启动「分批买卖（batched entry/exit）」四臂实验（A=基线 / B=只分批买 / C=只分批卖 / D=两者）于 half_year 十折。但**开跑前发现：分批粒度的权威冻结来源不存在**。

### 已核实的事实（2026-11-12，逐条给证据）

| # | 事实 | 证据 |
|---|---|---|
| 1 | **预注册无 §8.2、无 `tranches` 网格** | `docs/research/walkforward_prereg_v2_20261109.md` 章节止于 §5.2（`grep "^## \|^### "` 实测：§0–§5.2.1，无 §6/§7/§8）；`grep "tranches\|8\.2"` **零命中** |
| 2 | **方案 note 未定义四臂冻结数值** | `docs/agent/note/proposed/feature/2026-11-09-batched-entry-exit-plan.md`（679 行）只定义状态机语义（A.6 表 8 条退化规则），`grep "8\.2\|预注册"` 仅 2 处，均非参数网格来源 |
| 3 | **`BatchedPolicy` 类有默认值，但不是预注册冻结点** | `backtest/cnn_adapter/batched_order_strategy.py:77-87`：`tranches=3`、`interval=3`、`entry_band=10`、`exit_rank=20`、`exit_tranches=1`、`exit_interval=3`、`max_holdings=10`、`cash_reserve=0.005`、`lot_size=100`。类 docstring 写「预注册 §8.2 的单个网格点」，但该章节**不存在** — 这是**悬空引用** |
| 4 | **`exit_tranches` 只能取 1 或 2（代码硬校验）** | `batched_order_strategy.py:104`：`if self.exit_tranches > 2: raise ValueError("exit_tranches supports 1 or 2 in the frozen grid")` |
| 5 | **`exit_rank` 默认 20 与主档 600 语义不同** | `BatchedPolicy` 默认 `exit_rank=20`；主档 `walkforward_eval.py:161` `DEFAULT_PRIMARY_THRESHOLD=600`；第一门 `logs/gate1/plan.json` 实测用 `exit_rank: 600` |
| 6 | **`walkforward_eval.backtest_fold` 无 `strategy_factory`** | `inspect.signature` 实测 22 形参：`fold_name, parquet, out_root, preds_path, index_dir, price_basis, raw_market_dir, status_db, st_policy, fee_mode, fold_set, thresholds, primary_threshold, st_filter, st_filter_db, st_filter_lookback_days, train_protocol, write_ledger, board_cap, board_prefix, arm_identity_path, dividend_tax_policy` — **无 `strategy_factory`** |

### 关键结论

**B/C/D 三臂的分批粒度（`tranches` 取值、`exit_tranches` 组合）没有权威冻结来源，属于本实验的「新设计决策」。**

因此：
- **不得**就地取 `BatchedPolicy` 的类默认值（`tranches=3` / `exit_rank=20`）当作「预注册单点」——那只会在事后无法声明「不是看结果选的」；
- **不得**把 `exit_tranches>2` 当作候选（代码拒绝）；
- 必须先在本 note 中冻结取值，并产出可核的「跑前冻结」证据（见 Decision）。

## Decision

### 1. 冻结取值表（本 note 即权威来源）

| 参数 | 值 | 冻结依据 |
|---|---:|---|
| `max_holdings` | **10** | `target_strategy.py:78` `_MAX_HOLDINGS=10`；objective 硬约束「持仓 ≤10」 |
| `entry_band` | **10** | `logs/gate1/plan.json` `entry_band: 10` + 其 `entry_band_alignment` 字段：「band=10 与 v2 候选集等价（前提 strong_buy_threshold=0 / min_edge=0 / buy_eligible_lookup=None / rank_universe_lookup=None，且占用集定义一致）」 |
| `exit_rank` | **600** | 与主档退出阈值一致：`walkforward_eval.py:161` `DEFAULT_PRIMARY_THRESHOLD=600`；`logs/gate1/plan.json` `exit_rank: 600`。**明确不采用类默认 20**——20 与 600 语义不同，用 20 会变成另一个策略 |
| `interval` | **3** | `logs/gate1/plan.json` `interval: 3`；`batched_order_strategy.py:78` 默认 |
| `exit_interval` | **3** | `logs/gate1/plan.json` `exit_interval: 3`；`batched_order_strategy.py:82` 默认 |
| `cash_reserve` | **0.0** | `logs/gate1/plan.json` `cash_reserve: 0.0`。**不采用类默认 0.005**——主档是「现金在候选间等分、不留固定储备」，0.005 会引入未冻结的持现金政策 |
| `lot_size` | **100** | `logging/gate1/plan.json`；`batched_order_strategy.py:87` |
| `weight_mode` | **equal** | `logs/gate1/plan.json` |
| `tranches` | **B=3, C=1, D=3** | **本 note 新决策**（见 §2 理由） |
| `exit_tranches` | **B=1, C=2, D=2** | **本 note 新决策**（见 §2 理由）；代码仅允许 1/2 |

### 2. `tranches` / `exit_tranches` 的新设计决策理由

**`tranches=3`（B、D 臂）**：
- 3 是其类默认值（`batched_order_strategy.py:77`），也是方案 note 中唯一被点名的「真实分批」形态；
- 不取 2：2 批的粒度收益与 3 批接近，但 3 是既有默认，减少一个新决策面；
- 不取 4/5：无任何文档依据，且 `tranches` 越大越接近「每日小单」，与 `interval=3` 的语义耦合复杂；
- **明确承认**：这是本 note 的新决策，不是预注册继承。**若评审要求网格（2/3/4），须在本 note 补充后重开。**

**`tranches=1`（C 臂）**：
- C 臂只测「分批卖」，买入必须保持主档语义；`tranches=1` 是**退化臂**，其单笔预算「恰好等于 v2 的单笔预算」（方案 note L189 原文）；
- 第一门已用 `tranches=1` 做过 A 臂等价性核验（`logs/gate1/verdict.json` `verdict=PASS`）；
- **必须并列声明**：C 臂的买入侧**不是新政策**，只是主档语义的分批框架内退化实现。

**`exit_tranches=2`（C、D 臂）** 与 **`exit_tranches=1`（B 臂）**：
- **代码层硬限**：`exit_tranches` 只能 1 或 2（`batched_order_strategy.py:104`）；
- `exit_tranches=1` 的语义**严格等于 v2 的逐日重判**（方案 note L246 原文：「每个信号日重新看 `rank > exit_rank`，成立则发 `shares = int(account.positions[code].shares)`（全部 held）」）→ 所以 B 臂「只分批买」是对的；
- `exit_tranches=2` 是**新增退出政策**（方案 note L247：「触发当日冻结 `exit_leg_a_target_shares`……该冻结是**新增政策**，不是 v2 语义」）→ 必须显式声明 C/D 臂的卖出侧是新政策。

### 3. 四臂定义

| 臂 | `strategy_factory` | `tranches` | `exit_tranches` | 说明 |
|---|---|---:|---:|---|
| **A（基线）** | `None`（不走 BatchedOrderStrategy） | — | — | 现有 v2 主档，`backtest.json` 应与 `logs/walkforward_v2_halfyear/F*` 逐位相同 |
| **B（只分批买）** | `BatchedOrderStrategy` 工厂 | 3 | 1 | 买入分 3 批；卖出 = v2 逐日重判 |
| **C（只分批卖）** | 同上 | 1 | 2 | 买入 = v2 单笔预算；卖出分 2 批（**新政策**） |
| **D（两者）** | 同上 | 3 | 2 | 买入 3 批 + 卖出 2 批（**卖出新政策**） |

### 4. 「跑前冻结」的证据形态（必须产出）

开跑前必须生成并提交 `tmp/batched_arms_freeze.json`：

```json
{
  "frozen_at_utc": "<ISO8601>",
  "git_head": "<sha>",
  "arms": {
    "A": {"strategy_factory": null},
    "B": {"tranches": 3, "exit_tranches": 1, ...},
    "C": {"tranches": 1, "exit_tranches": 2, ...},
    "D": {"tranches": 3, "exit_tranches": 2, ...}
  },
  "common": {"entry_band": 10, "exit_rank": 600, "interval": 3,
             "exit_interval": 3, "max_holdings": 10,
             "cash_reserve": 0.0, "lot_size": 100, "weight_mode": "equal"},
  "sources": {"exit_rank": "walkforward_eval.py:161 + gate1/plan.json",
              "entry_band": "gate1/plan.json entry_band_alignment",
              "tranches": "本 note §2（新决策）", ...},
  "freeze_note": "docs/agent/note/proposed/feature/2026-11-12-batched-arms-freeze.md",
  "policy_sha256": "<self>"
}
```

启动器在开跑前：
1. 校验该 JSON 的 SHA256 与预期一致
2. 把其 `policy_sha256` + 四臂参数写入每个折的 `arm_identity.json`
3. 若校验失败 → **拒绝开跑**

### 5. 接线改动面（默认 `None` 零漂移）

| # | 位置 | 改动 | 零漂移条件 |
|---|---|---|---|
| 1 | `runner.py:306-323` | `strategy_factory` **已存在** | — |
| 2 | `walkforward_eval.py:856-861` (`backtest_fold`) | 新增 `strategy_factory=None`、`batched_policy=None` | `None` 时不注入 |
| 3 | `walkforward_eval.py:1060-1061`（target 网格透传） | 新增条件注入 | 仅非 `None` 时 |
| 4 | `walkforward_eval.py:1161-1166`（`_write_arm_identity`） | 扩展写 `arm_id`/`batched_policy`/`policy_sha256` | 仅非 `None` 时写 |
| 5 | `walkforward_eval.py:1939-1944`（`_build_parser`） | `--batched-arm {B,C,D}` + `--batched-policy-json` | 默认 `None` |

**必须的单测**：
- `strategy_factory=None and batched_policy=None` → `backtest.json` 与基线**逐位相同**（可复用 `test_board_cap_strategy.py::test_default_equals_parent_orders_verbatim` 的模式）
- `--batched-arm` 与 `--board-cap` 互斥（两套语义不得静默合并）
- 冻结 JSON SHA 校验失败 → 拒绝开跑

### 6. 产物身份（否则四臂文件级不可区分）

`backtest.json` 顶层**不加**字段（保持与 A 臂同结构，便于逐字段比较）；身份全在 `<fold>/arm_identity.json`：

```json
{"arm_id": "B", "policy": {...}, "policy_sha256": "...",
 "preds_sha256": "...", "fold": "F1", "train_protocol": "half_year",
 "primary_target": {"target_size": 100, "sell_buffer": 500}}
```

**⚠ 已知阻断**：`summarize` / `halfyear_preflight` / `v2_pipeline` **均不读 `arm_identity.json`**（grep 实测）。→ **四臂的任何汇总必须手工校验臂身份**，或先补 summary 读取。**在补齐前，四臂 `summary.json` 不得作为正式汇总。**

## Alternatives considered

### 1. 用 `BatchedPolicy` 类默认值直接当四臂参数
**落败**：类默认 `exit_rank=20` 与主档 `600` 语义不同；`cash_reserve=0.005` 引入未冻结的持现金政策；且类 docstring 引用的「预注册 §8.2」**不存在**（悬空引用）。→ 会把「未冻结的默认值」伪装成「预注册单点」。

### 2. 只做 B 臂（只分批买），跳过 C/D
**落败**：用户明确要求四臂；且 C/D 才涉及「分批卖」这一**新政策**（`exit_tranches=2`），跳过就测不到。

### 3. 用 `tranches ∈ {2,3,4}` 网格做参数扫描
**未采用（但可重启）**：网格会显著增加算力（每臂 ×3），且**本实验的首要问题是「分批是否有效」，不是「哪个粒度最优」**。参数扫描应在四臂显示出方向性之后再立新 note。
**若评审要求**：需在本 note 增加网格定义与冻结证据，且明确「多重比较」风险。

### 4. 就地用 `cnn_wt_batch` 分支（停在 `419a97b`）
**落败**：`git rev-list --count 419a97b..main` = **186**，直接 merge 会回退大量 main 提交。分批骨架已在 main（`419a97b` ancestor=YES），只需在 main 上补接线。

### 5. 让 `summary` 自行识别臂身份（先修 summary）
**未采用为前置条件**：修 `summarize` 读 sidecar 是独立改动，会与本次实验耦合。当前用「手工校验 `arm_identity.json` + 报告显式声明」替代；若评审要求，可另立 note 先修。

## Consequences

### 已确认的设计约束
- `exit_tranches` 只能 1/2（代码硬校验）
- `entry_band <= max_holdings`、`exit_rank >= entry_band`（类校验）
- C/D 臂的卖出侧是**新政策**，不是 v2 语义延伸
- `tranches=3` 是本 note 的**新决策**，非预注册继承

### 必须显式声明的边界
- 「6/10 提到 8/10」是**开发性对照假设，不是保证**
- 十折已反复使用（expanding / half_year / 18 点 / 7 阈值 / ledger / taxstress / boardcap3），**任何通过都不构成验收**
- 四臂产物**文件级不可区分**（身份只在 sidecar），汇总须手工校验
- 第四门成本字段须从 `ledger.jsonl` 反算（`backtest.json` 的 `fill_audit` 不分买卖、无佣金）

### 未测（本 note 不覆盖）
- 其他 `tranches` 粒度、其他 `exit_rank`、`cash_reserve > 0`
- 分批与板块上限 / 仓位设计的组合
- 跨折状态交接
