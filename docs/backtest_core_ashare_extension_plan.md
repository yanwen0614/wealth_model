# `backtest-core` 独立扩展方案：A 股公司行动与税务账本下沉设计

> **状态**：Phases 1–2 已落地（`backtest-core 0.3.0` / `0.3.1` / `0.3.2`，`v0.3.2 @ 1ba5fea`，`EXT_VERSION = "0.2.1"`）；`cnn` 侧旧 shim 与旧 wheel 已退役。  
> **目标范围**：将 `cnn` 仓库 `backtest/cnn_adapter/ca/` 及其税务/账本依赖闭包，以**独立扩展（extension）**形式下沉至相邻 `../backtest-core` 仓库，供 `quant` / `cnn` / `goal` 三仓库按需复用。  
> **版本基线**：设计起点为 `backtest-core == 0.2.3`（`cnn/wheels/backtest_core-0.2.3-py3-none-any.whl`，`quant/wheels/backtest_core-0.2.3-py3-none-any.whl`，`../backtest-core` `main @ 8ad59b9`）；当前行为 `backtest-core 0.3.2`。  
> **完成摘要**：`ext/ashare_ca` Phases 1–2 已随 `backtest-core 0.3.0`/`0.3.1`/`0.3.2` 落地（`v0.3.2 @ 1ba5fea`，`EXT_VERSION = "0.2.1"`）；`cnn` 已删除全部 17 个纯 re-export shim 与 `0.1.3`–`0.3.1` 旧 `backtest_core` wheel，仅保留 `0.3.2` wheel、`tax_ca_runner.py` 适配器与 `w1_prefix/prefix_attestor.py` 冻结 SHA-256 pin。`ext/ashare_rules` 与 `quant` 接入仍为后续工作。
>
> **阅读提示**：下文第 1–9 节保留原始设计快照（当时基线 `0.2.3` 且规划先留薄 shim）；当前状态以上述摘要与 [ENGINE_MAP_2026.md](ENGINE_MAP_2026.md) 为准。

---

## 1. 背景与目标

### 为什么下沉
1. **多仓复用诉求**：目前 `cnn` 的 `backtest/cnn_adapter/ca/` 已经沉淀了完整的公司行动事件模型、快照血缘校验、持股周期税务账本、现金委托调度与分红除权季原始状态查找逻辑（合计 **19 个文件、6,987 行**），并非 `cnn` 独有策略逻辑。
2. **避免重复踩性能坑**：`corporate_action_context.py` 原先在 `on_update()` 和 `account_actions_for_day()` 中逐次全量扫描 `snapshot.descriptors`，导致 4–9 月分红除权季（`F2/F4/F6/F10`）耗时放大 3–4×。此类**无市场语义的索引调度**理应在共享引擎扩展层一次性实现并受统一回归保护。

### 为什么以“独立扩展”形式下沉
- `backtest-core` 核心（`contracts/` / `policies/` / `engine/` / `evaluation/` / `io/` / `testing/`）当前保持**市场无关、数据源无关**（见 `../backtest-core/AGENTS.md` 依赖隔离红线）。
- A 股特有的 `dividend` / `right_issue` 中文列名（如 `每股派息税前`、`每股送转`、`股权登记日`、`除权除息日`）、涨跌停 tick 规则、`cash_dividend_20pct_stress` 压力口径与 SQLite/Parquet 原始数据读取，不应污染核心 `engine/` 或 `policies/`。
- 通过**独立扩展命名空间**下沉，既能让核心 6 子包保持零变更/零依赖污染，又能让三仓库共享同一套经验证的公司行动与税务实现。

---

## 2. 三仓库本质关系：`quant` / `cnn` / `backtest-core`

一句话定位：
- **`quant` 是生产底座（数据 + 调度 + 上层平台）**；
- **`cnn` 是模型实验室（特征/模型训练与研究，历史上顺带孵化了最重的 A 股回测账本）**；
- **`backtest-core` 是三仓共用的纯净结算内核（`quant` / `cnn` / `goal` 的统一回测裁判，只走单向 committed wheel 分发）**。

> 注：`goal` 在 `backtest-core/pyproject.toml` 与 `quant` 设计规格中同为三大消费仓之一，但当前 `D:\code\cnn_full_20260905\` 目录下未检出 `goal` 仓库。

### 2.1 依赖与数据流关系

```mermaid
flowchart LR
    subgraph DATA["生产与数据侧（仅 Linux 运行/测试）"]
        Q["quant<br/>(数据采集/因子/Prefect 调度<br/>含 quant-b4060 / 生产服务)"]
    end
    subgraph RESEARCH["模型与研究侧（Win + Linux GPU）"]
        C["cnn<br/>(CNNTransformer / 训练 / 特征研究<br/>现状: 堆积了 6,987 行 CA/税账)"]
    end
    subgraph SHARED["共享结算内核（纯 Python 跨平台）"]
        BC["backtest-core<br/>(contracts / policies / engine /<br/>evaluation / io / testing)"]
        EXT["ext/ashare_ca<br/>(本次下沉的独立扩展)"]
    end
    G["goal<br/>(规划同级消费仓，本地未检出)"]

    Q -- "导出 Parquet 面板 /<br/>quant-b4060 调推理" --> C
    Q -- "单向依赖 wheel 0.2.3<br/>(现状仅用基础订单引擎)" --> BC
    C -- "单向依赖 wheel 0.2.3" --> BC
    G -. "单向依赖 wheel" .-> BC
    EXT -- "单向依赖核心" --> BC
    C -. "下沉后薄 shim 复用" .-> EXT
    Q -. "下沉后直接复用<br/>(补齐 CA/税账)" .-> EXT
```

### 2.2 核心定位与现状差异对比

| 维度 | `quant` | `cnn` | `backtest-core` |
|---|---|---|---|
| **本质角色** | 数据底座 + 生产调度与上层业务平台 | 模型训练与策略研究实验室 | 共享纯净回测引擎内核（唯一结算裁判） |
| **核心资产** | `amazingdata`/`tgw` 采集、SQLite/Parquet `quant-data/`（dev/prd）、因子与校验框架、Prefect 部署（`quant-daily`/`weekly`/`monthly`/`feature`/`reconcile`/`quant-b4060`）、`fastapi`/`alembic` 服务 | `CNNTransformer`、`train.py`、`EMDLoss`、`B4060_robust_v2` 基线权重、按折研究脚本；**历史偶然堆积了 19 文件 / 6,987 行 A 股 CA/税账** | 6 个单向分层子包（`contracts` → `policies`/`evaluation`/`io`/`testing` → `engine`），轻依赖（`numpy`/`pandas`/`pyarrow`/`PyYAML`/`pydantic>=2`） |
| **运行平台** | **仅 Linux**（生产/运行/测试）；Windows 仅编辑与静态检查，含 `fcntl.flock`/`os.killpg` | **Windows + Linux**（`torch cu130(win)/cu126(linux)` + `xgboost`） | **纯跨平台 Python `>=3.12,<3.13`**（禁 POSIX 专属、CUDA 或数据 SDK） |
| **回测现状** | `src/core/backtesting/adapters/` 已接 `backtest_core 0.2.3`，但**未传 `cash_policy` 与 `QuantityRule`**（仅保持全局 `lot_size=100` 整手算术），**零 CA/税账逻辑** | 持有目前最完整的 A 股公司行动、分红预扣税与持股周期税账本（`backtest/cnn_adapter/{ca,tax_ledger,tax_execution,tax_cash_policy,tax_ca_runner}`） | 核心保持市场无关，尚无 A 股 CA/税账能力 |
| **下沉后的关系** | 直接复用 `backtest_core.ext.ashare_ca`，无需复制或 import `cnn` | 退回为模型研究仓 + 薄 re-export shim | 成为**唯一**权威 A 股公司行动与税务账本来源 |

### 2.3 为什么这样划界能消除结构债

1. **终结 `cnn` 和 `quant` 的“错位拥有”**：生产侧（`quant`）应该和研究侧（`cnn`）用完全同一套公司行动与税账口径，而不是让模型研究仓私藏 6,987 行权威账本、生产仓停留在 `lot_size=100` 无税账模式。
2. **维持零互导**：`quant` 只通过**数据产物和任务触发**（如 `quant-b4060` 导出单日快照并调推理）对接 `cnn`，代码层面绝不出现 `quant import cnn` 或 `cnn import quant`。
3. **守住跨平台与依赖红线**：下沉到 `backtest-core` 的代码必须是纯跨平台 Python——不能把 `quant` 的 `fcntl`/`os.killpg`/Prefect/数据库 SDK，也不能把 `cnn` 的 `torch`/`xgboost`/GPU 依赖带进内核。

---

## 3. 现状盘点：完整依赖闭包

### 3.1 需要纳入盘点的 19 个文件（共 6,987 行）

| 层级 | `cnn/backtest/cnn_adapter/` 路径 | 行数 | 主要职责 | 外部/跨层依赖 |
|---|---|---:|---|---|
| **CA 事件与调度（核心）** | `ca/__init__.py` | 1 | 包入口 | 无 |
| | `ca/corporate_actions.py` | 382 | `CorporateActionEvent` / `Provider` / `Projection` / `TaxPolicy` | `backtest_core.contracts.account_actions` |
| | `ca/corporate_action_snapshot_loader.py` | 164 | `ActionDescriptor` / `CorporateActionSnapshot` / SQLite 导出 `row_hash` 校验 | `.corporate_actions`、按需 `.cached_dividend_view` |
| | `ca/corporate_action_context.py` | 302 | `CorporateActionContext`（**注：当前工作区有未提交的索引优化补丁**） | `backtest_core.contracts.{account,account_actions,execution_feedback}`、`.tax_delegation`（运行时） |
| | `ca/cached_dividend_view.py` | 699 | 缓存分红视图（`cached_dividend_view_v1` / `source_native_dividend_view_v1`） | `..tax_ledger.contracts`、`.corporate_action_snapshot_loader`、`.corporate_actions`、`.tax_binding` |
| | `ca/phase_facts.py` | 512 | 阶段事实结构与哈希/序列化校验 | 仅标准库 |
| **税务账本（纯 stdlib）** | `tax_ledger/__init__.py` | 28 | 出口 | 包内 |
| | `tax_ledger/calendar.py` | 52 | 持股期限日历与 `POLICY_RECORD_START` | `.contracts` |
| | `tax_ledger/contracts.py` | 702 | 股息/批次/义务/数量绑定契约（`DividendEventV2`、`CAQuantityBinding*` 等） | 仅标准库 |
| | `tax_ledger/ledger.py` | 462 | `HoldingTaxLedger` 持股税账本 | `.calendar`、`.contracts` |
| | `tax_ledger/serialization.py` | 158 | checkpoint 序列化 | `.contracts` |
| **税务绑定与运行编排** | `ca/tax_binding.py` | 369 | 声明绑定（`BindingScope`、`CashSourceFact`、`bind_tax_declarations`） | `backtest_core.contracts.account_actions`、`..tax_cash_policy`、`..tax_ledger.contracts`、`.corporate_action_snapshot_loader`、`.corporate_actions` |
| | `ca/tax_delegation.py` | 401 | `CashTaxDelegation`、`FreshAccountReset`、`build_tax_delegation_plan` | `backtest_core.contracts.*`、`..tax_cash_policy`、`..tax_execution`、`..tax_ledger.contracts`、`.corporate_action_context`、`.tax_binding` |
| | `tax_execution.py` | 731 | 税款收付执行与 `receipt_amount_matches_entitlement` | `backtest_core.contracts.*`、`backtest_core.engine.cash`、`.tax_ledger.*` |
| | `tax_cash_policy.py` | 787 | `StatutoryTaxCashPolicy`、`DividendDeclaration`、`run_tax_account_backtest` | `backtest_core.{contracts.*,engine}`、`.tax_execution`、`.tax_ledger.*` |
| | `tax_ca_runner.py` | 283 | 单所有权 CA/tax 运行器与 `ExposureAudit` | `backtest_core.contracts.*`、`.ca.*`、`.tax_cash_policy`、`.tax_ledger.*`、**`.execution_ledger.CompositeObserver`** |
| **A 股原始 IO 适配** | `ca/raw_market_inputs.py` | 335 | 原始日线 Parquet 读取与窗口化 | `numpy`、`pandas`、`pyarrow` |
| | `ca/raw_market_provider.py` | 122 | `CnnRawMarketDataProvider`（实现 `MarketDataProvider`） | `backtest_core.contracts.market`、`.raw_market_inputs` |
| | `ca/raw_execution_states.py` | 497 | `RawExecutionStateLookup`、`StRoster`、`load_st_roster`（含 `sqlite3` 与 `_HISTORY_CACHE_CODES=4096` LRU） | `pandas`、`pyarrow`、`sqlite3`、**`backtest.cnn_adapter.market`（7 个私有符号）** |

> **关键发现**：`ca/` 并不是独立目录。`ca/tax_binding.py` 与 `ca/tax_delegation.py` 反向依赖 `tax_ledger/`、`tax_execution.py`、`tax_cash_policy.py`；因此“把整个逻辑下沉”实际上包含 **`ca/` + `tax_ledger/` + `tax_execution.py` + `tax_cash_policy.py` + `tax_ca_runner.py`（共 19 个文件）**。

### 3.2 必须显式处理的 4 个耦合与风险点

1. **`backtest.cnn_adapter.market` 的 7 个私有符号**：  
   `ca/raw_execution_states.py` 仅导入了 `_MAIN_BOARD_PCT`、`_ST_PCT`、`_TICK`、`_finite_decimal`、`_limit_price`、`_market_and_pct`、`_to_cents`。下沉时需将这组纯 A 股涨跌停/分值工具抽成扩展内独立模块（如 `ashare_rules.py`），不得反向依赖 `cnn`。
2. **`execution_ledger.CompositeObserver`**：  
   `tax_ca_runner.py` 引用了 `.execution_ledger.CompositeObserver`。需确认其实现体量，决定是移入扩展 `observers.py` 还是通过构造/参数注入。
3. **`cnn` 工作区正在进行的本地修改**：  
   `backtest/cnn_adapter/ca/corporate_action_context.py` 当前已有未提交补丁，预建了 `_prefixes`、`_record_ids`、`_descriptor_identities`、`_by_record_id`、`_by_active_day`、`_event_none_with_record`。下沉时必须先合入/吸收这份优化，**并且注意补全 `cash_tax_delegate is not None` 分支**（该分支目前仍遍历全量 `self.snapshot.descriptors`）。
4. **`w1_prefix/prefix_attestor.py` 的 SHA-256 冻结清单（高危兼容性陷阱）**：  
   `backtest/cnn_adapter/w1_prefix/prefix_attestor.py` 第 29–31 行硬编码校验了以下 4 个文件的 SHA-256：
   - `ca/corporate_action_context.py`
   - `ca/corporate_action_snapshot_loader.py`
   - `ca/raw_market_provider.py`
   - `ca/raw_market_inputs.py`  
   且 `cnn/AGENTS.md` 明确约定：`test_prefix_attestor` / `test_prefix_ledger_verifier` 的 pin 不符为**故意保留，禁止修绿**。因此：
   - 下沉迁移后，`cnn` 侧**保留薄 re-export shim** 仅保证运行时 `import` 兼容，**不要**为了“修绿”去改 `prefix_attestor.py` 的哈希清单。
   - 若未来要重做 W1 前缀核验，另立版本化 attestor，不覆盖历史冻结件。

---

## 4. 打包形态选型：怎么做到“独立扩展”

| 方案 | 形态 | 优点 | 缺点 | 建议 |
|---|---|---|---|---|
| **方案 A（推荐）** | **同仓独立扩展子包 + 可选 extra**<br>`backtest-core/src/backtest_core/ext/ashare_ca/`<br>`[project.optional-dependencies] ashare-ca = [...]` | - 核心 6 子包完全不动、零反向依赖<br>- 三仓继续只维护 **1 个 committed wheel**（`wheels/backtest_core-<ver>-py3-none-any.whl`）<br>- 一次 CI、一次 `ruff`/`pyright`/`unittest`<br>- 与 `backtest-core` `contracts`/`engine` 同版本锁死，杜绝跨包版本错配<br>- 内部边界完全自包含，未来可 1:1 `git mv` 拆为独立包 | - Wheel 体积略增（~7,000 行纯 Python，增加约 <100 KB）<br>- 包版本号与 `backtest-core` 联动 bump | **阶段 1–2 首选** |
| **方案 B** | **独立发行包（新 wheel）**<br>`backtest-core-ashare-ca`（独立仓库或 monorepo `packages/`） | - 物理彻底隔离，独立发版<br>- 可完全独立声明 `pyarrow` / `pandas` / `sqlite` 等依赖 | - 三仓各多一套 `wheels/*.whl` + `pyproject.toml` + `uv.lock` 三件套<br>- 与 `backtest-core` 内部契约联动修改时必须双包先后 bump + 发版 + 联调<br>- 测试/CI/版本矩阵成本翻倍 | 仅当外部团队独立消费或发版节奏明显分化时再拆 |

> **务实建议**：先按 **方案 A**（`backtest_core.ext.ashare_ca` + optional extra `ashare-ca`）落地，并强制遵守一条拆分纪律：**`ext/ashare_ca/` 只允许单向依赖 `backtest_core.{contracts,engine,policies}` 与自身内部模块，禁止核心 6 子包反向 import `ext/`，也禁止任何 `quant`/`cnn`/`goal` 引用**。这样将来如果确实需要方案 B，只需把 `src/backtest_core/ext/ashare_ca/` 整目录切出成独立包即可，零重构成本。

*注：若希望进一步避免在 `backtest_core` 顶层包里显式增加 `ext` 依赖，在 `pyproject.toml` 中通过 `ashare-ca` optional extra 声明可选依赖（当前 `backtest-core` 基础依赖已含 `numpy`、`pandas`、`pyarrow`、`PyYAML`、`pydantic>=2`，因此 `ashare-ca` 现阶段甚至无新增第三方包依赖，主要承担逻辑与 API 分界职责；若将来引入特定数据库驱动可放进该 extra）。*

---

## 5. 目标架构与模块映射

### 5.1 依赖方向图

```mermaid
flowchart TD
    CORE["backtest_core 核心 (contracts / policies / engine / evaluation / io / testing)"]
    TAX["ext/ashare_ca/tax_ledger (纯 stdlib 持股税账本)"]
    CA["ext/ashare_ca/ca_core (事件/快照/索引调度/绑定/委托)"]
    TAXEXEC["ext/ashare_ca/tax_exec (tax_execution / tax_cash_policy / runner)"]
    IO["ext/ashare_ca/ashare_io (可选: 原始行情 Parquet / ST 名单 / 涨跌停规则)"]
    CNN["cnn/backtest/cnn_adapter (薄 shim + 策略/回测入口)"]
    QUANT["quant / goal 消费仓"]

    CA --> CORE
    CA --> TAX
    TAXEXEC --> CORE
    TAXEXEC --> TAX
    TAXEXEC --> CA
    IO --> CORE
    CNN --> CA
    CNN --> TAXEXEC
    CNN --> IO
    QUANT --> CA
    QUANT --> TAXEXEC
```

### 5.2 19 个文件的 1:1 迁移映射

```text
backtest-core/src/backtest_core/ext/ashare_ca/
├── __init__.py                 # 精简公共出口 + VERSION/SCHEMA 常量
├── _version.py                 # 独立扩展语义版本（例如 EXT_VERSION = "0.1.0"）
├── ca_core/                    # 无重 IO、仅依赖 core.contracts + tax_ledger
│   ├── corporate_actions.py          <- cnn: ca/corporate_actions.py
│   ├── snapshot_loader.py            <- cnn: ca/corporate_action_snapshot_loader.py
│   ├── event_index.py                <- 新增：通用无市场语义日期/record_id 索引器
│   ├── context.py                    <- cnn: ca/corporate_action_context.py（吸收未提交补丁）
│   ├── cached_dividend_view.py       <- cnn: ca/cached_dividend_view.py
│   ├── phase_facts.py                <- cnn: ca/phase_facts.py
│   ├── tax_binding.py                <- cnn: ca/tax_binding.py
│   └── tax_delegation.py             <- cnn: ca/tax_delegation.py
├── tax_ledger/                 # 纯 stdlib，零第三方依赖
│   ├── __init__.py                   <- cnn: tax_ledger/__init__.py
│   ├── calendar.py                   <- cnn: tax_ledger/calendar.py
│   ├── contracts.py                  <- cnn: tax_ledger/contracts.py
│   ├── ledger.py                     <- cnn: tax_ledger/ledger.py
│   └── serialization.py              <- cnn: tax_ledger/serialization.py
├── tax_exec/                   # 执行与编排
│   ├── tax_execution.py              <- cnn: tax_execution.py
│   ├── tax_cash_policy.py            <- cnn: tax_cash_policy.py
│   ├── observers.py                  <- 新增/迁入 CompositeObserver（按需）
│   └── runner.py                     <- cnn: tax_ca_runner.py
└── ashare_io/                  # A 股原始数据读取（可按阶段二并入或独立开关）
    ├── ashare_rules.py               <- 从 cnn: market.py 抽取 7 个私有函数（_TICK 等）
    ├── raw_market_inputs.py          <- cnn: ca/raw_market_inputs.py
    ├── raw_market_provider.py        <- cnn: ca/raw_market_provider.py（类可重命名为 AShareRawMarketDataProvider，cnn 留别名 CnnRawMarketDataProvider）
    └── raw_execution_states.py       <- cnn: ca/raw_execution_states.py
```

**明确不迁入本扩展的 `cnn` 模块（留待各自仓库或二期评估）**：
- `target_strategy.py`、`order_strategy.py`、`staged_*`（策略与选股逻辑）
- `runner.py`、`portfolio_*`（`cnn` 实验编排与报告）
- `w1_prefix/*`（历史一次性冻结取证脚本）
- `historical_costs.py`、`quantity_rules.py`（若多仓也需要，另立 `ext/ashare_rules` 或二期并入）

---

## 6. 关键设计与性能优化要求

1. **通用事件索引器 `ca_core/event_index.py`（彻底根治分红季 O(N) 扫描）**：
   - 在 `CorporateActionContext.__init__` 一次性预建：
     - `prefixes: tuple[str, ...]`
     - `record_ids: tuple[str, ...]`
     - `descriptor_identities: frozenset[tuple[str, str, str]]`
     - `by_record_id: dict[str, tuple[int, ...]]`
     - `by_active_day: dict[date, tuple[int, ...]]`（按 `record_date` / `ex_date` / `pay_date` / `listing_date` 分桶，保留原始下标升序以保证操作与 `_issues` 报错顺序逐位一致）
     - `event_none_with_record: tuple[int, ...]`
   - **必须同时覆盖两条路径**：
     - 普通路径（`cash_tax_delegate is None`）：`on_update` 仅扫描 `record_positions` 命中的下标，`account_actions_for_day` 仅扫描 `by_active_day[day]` 与 `event_none_with_record` 补集。
     - **委托路径（`cash_tax_delegate is not None`）**：现有未提交补丁此处仍回退为全量 `for item in self.snapshot.descriptors:`。下沉时需同步按 `record_operation_id` 与持仓/活跃标的集合索引（若 `unresolved_position_exposure` 需检测“未登记但当前持仓标的”，则按 `instrument_id` 预建 `by_instrument_id`，仅扫描 `positions ∪ locked ∪ unlisted` 命中的标的）。
2. **`RawExecutionStateLookup` 参数化**：
   - 将 `_HISTORY_CACHE_CODES = 4096`、`_RAW_BYTES_CACHE_MAX = 1024`、`_ROSTER_HISTORY_DAYS = 400` 改为构造参数默认值，避免不同内存规格机器硬编码抖动或 OOM。
3. **禁止隐式路径与硬编码表名泄漏**：
   - `raw_market_inputs.py`、`raw_execution_states.py`、`snapshot_loader.py` 一律接收调用方显式传入的 `Path` / `sqlite` 路径，不读 `QUANT_*` 环境变量或 `Z:\`。
4. **复用 `backtest-core` 既有契约与红线**：
   - 严格保持 `contracts` → `policies` → `engine` 单向依赖；`ext/ashare_ca` 不修改 `contracts/` 或 `engine/` 默认行为。
   - **不改既有默认费率/税务口径**（`pretax` vs `cash_dividend_20pct_stress` 继续显式传参，不设静默默认切换）。
   - `pyright`（`standard` 模式）与 `ruff`（`line-length=120`）全绿。
5. **消除 `tax_binding` ↔ `tax_cash_policy` 的循环 import**：
   - 迁移时检查 `ca/tax_binding.py`、`ca/tax_delegation.py` 与 `tax_cash_policy.py` 之间的双向/深层引用；将 `DividendDeclaration`、`GuardRecordMapping` 等纯数据结构沉入 `tax_ledger/contracts.py` 或 `ca_core/contracts.py`，确保 `tax_ledger` → `ca_core` → `tax_exec` 单向无环。
6. **公共 API 与版本标记**：
   - 在 `ext/ashare_ca/__init__.py` 暴露稳定入口及 `EXT_VERSION`；同时保留 `cached_dividend_view_v1`、`source_native_dividend_view_v1` 等既有 `NAMESPACE` 字符串**逐字不变**，保证历史序列化产物与哈希校验不破坏。

---

## 7. 分阶段迁移路线（Phase 0–4）

| 阶段 | 内容 | 产出与验收门 | 回滚成本 |
|---|---|---|---|
| **Phase 0：收口前提** | 1. 完成并验证 `cnn` 当前未提交的 `corporate_action_context.py` 补丁。<br>2. 锁定 `F2/F4/F6/F10`（分红季）与 `F9/F11/F12` 的基线黄金输出 JSON（收益、Sharpe、MDD、成交笔数、`stale=0`、分红应收/已付/预扣税）。 | 既有测试通过；基线快照落盘。 | 零 |
| **Phase 1：在 `backtest-core` 新建 `ext/ashare_ca/`（一期纯逻辑 `0.3.0`，二期 `ashare_io` `0.3.x`）** | 1. **一期（`0.3.0`）**：在 `../backtest-core` 新建 `src/backtest_core/ext/ashare_ca/`，一次定好完整目录边界，先迁入**跨平台纯逻辑核心** `tax_ledger/`、`ca_core/`（含统一索引器，覆盖普通与委托两条路径）、`tax_exec/`（及按需抽出的 `observers.py`）。<br>2. **二期（`0.3.x`）**：先核对 `quant` 的 K 线读取/SQLite 表 schema 与 `cnn` 是否一致；确认后再迁入 `ashare_io/`（`ashare_rules.py`、`raw_market_inputs.py`、`raw_market_provider.py`、`raw_execution_states.py` 并参数化 LRU 缓存）；若 schema 有差异则保留薄 adapter。<br>3. `pyproject.toml` bump 版本（`0.2.3 -> 0.3.0`）并新增 `[project.optional-dependencies] ashare-ca = []`；确保 `packages = ["src/backtest_core"]` 打包包含 `ext/`。<br>4. 迁入对应纯逻辑单元测试至 `backtest-core/tests/ext_ashare_ca/`。 | - 核心 675 用例全绿且未改核心子包<br>- 新迁 `ext_ashare_ca` 用例全绿<br>- `uv run ruff check .` 零告警<br>- `uv run pyright` 零错误 | 独立分支，可直接丢弃 |
| **Phase 2：构建并升级 `cnn` 的 committed wheel** | 1. 在 `../backtest-core` 执行 `uv build --wheel` 生成 `dist/backtest_core-0.3.0-py3-none-any.whl`。<br>2. 严格按 `ENGINE_MAP_2026.md` 升级三件套：拷入 `cnn/wheels/`、改 `cnn/pyproject.toml` `[tool.uv.sources]`、`uv lock --upgrade-package backtest-core`。<br>3. 核对 `import backtest_core` 落点为 `site-packages`（无 `_editable_` 残留）。 | `cnn` 安装 `backtest_core 0.3.0` 成功，可 `from backtest_core.ext.ashare_ca import ...`。 | 回退三件套提交 |
| **Phase 3：`cnn` 切换为薄 shim + 全量回归** | 1. 将 `cnn/backtest/cnn_adapter/ca/*.py`、`tax_ledger/*.py`、`tax_execution.py`、`tax_cash_policy.py`、`tax_ca_runner.py` 替换为 `from backtest_core.ext.ashare_ca... import *`（薄兼容层，保持所有 `cnn` 内部/脚本/测试的 import 路径和 mock patch 兼容）。<br>2. **注意 `unittest.mock.patch` 路径**（如 `test_staged_production_inputs.py:245` patch 了 `backtest.cnn_adapter.ca.raw_market_provider.read_raw_market_inputs`，以及 `test_halfyear_gate1_run.py:214` patch 了 `...raw_execution_states.sqlite3.connect`）——这些测试需同步把 patch 目标改到新模块路径或保留对应包装点。<br>3. 保持 `w1_prefix/prefix_attestor.py` 原样不动。 | - 涉及的 **50 个测试文件** 逐项通过（`test_prefix_attestor` / `test_prefix_ledger_verifier` 维持既有故意保留状态，不修绿）<br>- `F2/F4/F6/F10` 分红季真实回测与 Phase 0 黄金基线**逐字段 `max_diff == 0.0`、`stale == 0`**，并实测耗时下降幅度。 | 回退 shim 提交 |
| **Phase 4：多仓接入与可选拆包** | 1. 在 `quant` 同样按三件套升级 wheel，让 `quant/src/core/backtesting/adapters/` 从当前无 `cash_policy` / 全局 `lot_size=100` 路径按需接入 `backtest_core.ext.ashare_ca`；`goal` 后续按同样方式接入。<br>2. 若未来出现外部团队独立发版需求，直接将 `src/backtest_core/ext/ashare_ca/` 拆为独立发行包 `backtest-core-ashare-ca`。 | `quant` / `cnn` 共享同一套权威实现与测试。 | 按仓回退 |

---

## 8. 验收矩阵与核心命令

### 8.1 `backtest-core` 侧检查（Phase 1）
```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run ruff check .
uv run pyright
uv build --wheel
```
必测边界：
- **索引器等价性**：在随机生成的 5,000 条分红事件（含 `right_issue`、`event=None`、`record_date==None`、`ex_date==pay_date`、多标的同日除权、同 `record_id` 重复项）上，对比旧版全扫实现与新版索引器：返回元组顺序、长度、`account_actions_for_day` 操作对象、`_issues` 异常信息与触发顺序 **100% 相同**。
- **委托路径索引等价性**：`cash_tax_delegate is not None` 分支同样做 100% 等价回归。
- **零反向依赖断言**：单元测试检查 `sys.modules` / AST 中 `backtest_core.{contracts,policies,engine,evaluation,io,testing}` 不 import `backtest_core.ext`，且 `ext/ashare_ca` 不 import `cnn` / `quant` / `goal`。

### 8.2 `cnn` 侧检查（Phase 2–3）
```bash
# 1. 受影响的 50 个测试文件回归（按模块跑）
uv run --project . python -m unittest tests.unit.backtest.test_corporate_action_context tests.unit.backtest.test_corporate_actions tests.unit.backtest.test_corporate_action_snapshot_loader tests.unit.backtest.test_cached_dividend_view tests.unit.backtest.test_tax_binding tests.unit.backtest.test_tax_ca_delegation tests.unit.backtest.test_tax_ca_runner tests.unit.backtest.test_tax_cash_policy tests.unit.backtest.test_tax_execution tests.unit.backtest.test_tax_ledger tests.unit.backtest.test_raw_execution_states tests.unit.backtest.test_raw_market_inputs tests.unit.backtest.test_raw_market_provider

# 2. 最小门 + 静态检查
uv run --project . python -m compileall -q data training backtest config scripts models criterion log_manager tests train.py train_retail.py
uv run ruff check .
```
- **真实分红季黄金对比**：`F2/F4/F6/F10` 在 `cash_dividend_20pct_stress` + `st_policy="roster"` 下，`total_return` / `annual` / `sharpe` / `mdd` / `turnover` / `gross_cash_dividends_paid` / `withheld_cash_dividends_paid` / `stale` 与 Phase 0 **逐位一致（`max_diff == 0.0`）**，且记录单折耗时前后对比。

---

## 9. 已拍板决策与理由

| 决策项 | 定案 | 核心理由 |
|---|---|---|
| **1. 打包形态** | **方案 A**：同仓独立扩展子包 `backtest_core.ext.ashare_ca` + optional extra `ashare-ca`（单 committed wheel） | 避免三仓同时维护双 wheel / 双 `uv.lock` / 双 CI 版本矩阵；严格单向依赖红线（核心 6 子包禁 import `ext/`），以后真需拆方案 B 可 1:1 `git mv` 零重构迁移。 |
| **2. 迁入范围** | **分两期执行，但目录一次定好**<br>• 一期（`0.3.0`）：`tax_ledger/` + `ca_core/`（含普通与委托双路径索引器）+ `tax_exec/`（+ `observers.py`）<br>• 二期（`0.3.x`）：`ashare_io/`（`ashare_rules.py`、`raw_market_inputs.py`、`raw_market_provider.py`、`raw_execution_states.py` 并参数化 LRU） | 一期零 IO / 表结构耦合，`quant` 与 `cnn` 立刻共享同一套跨平台权威 CA/税账逻辑；二期先核对 `quant` 的 K 线读取/SQLite schema 与 `cnn` 是否一致再沉，避免把 `cnn` 私有表结构硬塞进公共库。 |
| **3. 关联规则模块** | `historical_costs.py`、`quantity_rules.py` **不混入** `ext/ashare_ca`，列为独立兄弟扩展 `ext/ashare_rules`（二期评估） | 保持 `ashare_ca` 职责单一（仅公司行动与税账），且 `quant` 后续若想从全局 `lot_size=100` 接入手续费/数量规则可独立按需启用。 |
| **4. `w1_prefix` 冻结兼容** | **维持 `prefix_attestor.py` 冻结 SHA-256 不变（绝不修绿）**，`cnn` 侧留薄 re-export shim 兼容运行导入 | 遵循 `cnn/AGENTS.md` 既有约定；保留历史取证不可篡改性，如需新核验另立版本化 attestor。 |
