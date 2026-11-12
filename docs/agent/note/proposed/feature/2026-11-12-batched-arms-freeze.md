# Agent Note: 分批四臂（A/B/C/D）与预注册 §8.2 网格的映射

Status: proposed — 预注册 §8.2 已冻结 19 次运行网格；四臂 A/B/C/D 与它的**映射关系**尚未定义，需本 note 裁决

## Problem

用户要求启动「分批买卖（batched entry/exit）」四臂实验（A=基线 / B=只分批买 / C=只分批卖 / D=两者）。但**四臂这套分类与预注册的网格不是同一套维度**——必须先定义映射，否则会产出与 §8.2 不可比的"新策略"。

### 权威冻结来源（已核实，2026-11-12）

**`docs/research/walkforward_prereg_20261101.md` §8「分批入场/分批退出策略族（2026-11-01 冻结，先于任何分批收益数字）」**：

| 章节 | 内容 |
|---|---|
| §8.1 | 现有 staged 机制的能力边界（结论：**不能复用**，须新建并行实现） |
| §8.2 | **网格：19 次运行 = 16 分批 + 3 外部对照** |
| §8.3 | 分批策略的精确契约（排名/建仓/预算/批次日程/连续性/退出/缺失/持仓上限 8 条） |
| §8.4 | 追加判据第 11–13 条（对照组并列、税后 ≥0 硬门槛、批次维度稳定性） |
| §8.5 | 报告要求（16+3 全部落盘，不得只报最好几档） |
| §8.6 | **冻结先于数字**（试算只在 F1 复跑 §4 主参数，未参与网格设计） |
| §8.7 | 唯一实现：`scripts/research/staged_policy_sweep.py` |

### §8.2 网格实测（`build_grid()` 跑出来的 16 点，非抄写）

```
A 档主族 12 = N∈{2,3} × k∈{1,3} × w∈{equal,front,back}
   固定: entry_band=10, exit_rank=20, continuity=off, exit_tranches=1
   逐点: A_N2_k1_equal / A_N2_k1_front / A_N2_k1_back / A_N2_k3_equal / A_N2_k3_front / A_N2_k3_back
         A_N3_k1_equal / A_N3_k1_front / A_N3_k1_back / A_N3_k3_equal / A_N3_k3_front / A_N3_k3_back
B 档一阶扰动 3 = B_continuity(cont=on) / B_exit2(exit_t=2) / B_exit_rank10(exit_rank=10)
C 档退化对照 1 = C_batch1_n1 (N=1, band=10, exit_rank=20, 全卖)
外部对照 3（§4 既有主参数，必须并列）= target 100/500、target 100/0、rolling topn=10
```

**全部 16 点共同固定值（实测 `build_grid()`）**：
```
entry_band = 10
exit_rank  = 20          ← 预注册冻结值，不是 600
cash_reserve = 0.005     ← 对应 §8.3 第 3 条「可用现金 × 0.995」
max_holdings = 10
lot_size = 100
exit_interval (k_exit) = 3
```

**主参数（§8.2 事前指定）**：`A_N3_k3_equal`（N=3、k=3、等权、continuity=off、全卖退出、band=10、exit_rank=20）。

### 已核实的关键代码事实

| 事实 | 证据 |
|---|---|
| `BatchedPolicy` docstring 引用的「预注册 §8.2」**是真实存在的引用** | `batched_order_strategy.py:73-87` + `walkforward_prereg_20261101.md:192` |
| `exit_rank=20` 是冻结值 | `build_grid()` 实测 16 点全为 20；§8.2 L219「20 与 `entry_band=10` 构成 10 名滞后带」 |
| `cash_reserve=0.005` 是冻结值 | `build_grid()` 实测全为 0.005；§8.3 L229「超过 `可用现金 × 0.995` 时按比例整体缩放」 |
| `exit_tranches` 只能 1/2 | `batched_order_strategy.py:104` 硬校验 |
| §8.7 称 `staged_policy_sweep.py` 是「本章唯一实现」 | `walkforward_prereg_20261101.md:290` |

### 真正的阻塞（不是「没参数」）

**四臂 A/B/C/D 与 §8.2 的 19 次运行网格如何对应，是否只跑其中 4 个点——这是映射决策，需本 note 裁决。**

具体歧义：
1. **A（基线）** 对应哪个？§8.2 的外部对照 `target 100/500`（§4 主参数）？还是 `C_batch1_n1`（N=1 退化）？两者语义不同：前者是 `target_strategy`（一次买入 100 名候选带内补槽），后者是 `BatchedOrderStrategy` 的 N=1（一次全入 + exit_rank=20 全卖）。
2. **B（只分批买）** 对应 §8.2 的哪个？`A_N3_k3_equal` 是「分批买 + 全卖」（`exit_tranches=1`）——这**正好就是 B 臂的定义**。
3. **C（只分批卖）** 对应哪个？§8.2 的 `B_exit2` 是「分批卖，但买入仍 N=3 k=3」——不是「只分批卖」。**§8.2 没有「N=1 买入 + 分批卖」这个点。**
4. **D（两者）** 对应哪个？若 D = N=3 + exit_tranches=2，那与 `B_exit2` 相同。

## Decision

### 1. 四臂映射（本 note 裁决）

| 四臂 | 映射到 §8.2 的点 | 是否在冻结网格内 |
|---|---|---|
| **A（基线）** | **外部对照 `target 100/500`**（§4 主参数，非分批） | ✅ 在（§8.2 外部对照 3 之一） |
| **B（只分批买）** | **`A_N3_k3_equal`**（N=3, k=3, equal, continuity=off, `exit_tranches=1` 全卖, band=10, exit_rank=20） | ✅ 在（§8.2 主参数） |
| **C（只分批卖）** | **§8.2 无对应点** → 需新建 `C_exit2_n1`（N=1 买入 + `exit_tranches=2`） | ❌ **不在冻结网格内** |
| **D（两者）** | **`B_exit2`**（N=3, k=3, equal, `exit_tranches=2`, k_exit=3, band=10, exit_rank=20） | ✅ 在（§8.2 B 档扰动） |

**关键结论：C 臂不在预注册网格内。** 若要跑 C，必须：
- 显式声明为**偏离预注册**（新增一个 §8.2 没有的点）
- 说明理由：§8.2 的 `B_exit2` 只测「分批买 + 分批卖」的组合效应，**无法分离「分批卖」单独的作用**；C 臂的价值正是这个分离
- 并声明：C 的结果**不得**与 §8.2 的 16 点同表比较（不同网格）

**替代方案（若评审不接受新增点）**：放弃 C 臂，只跑 A / B / D 三臂，全部在 §8.2 网格内。

### 2. 冻结参数（全部照 §8.2/§8.3，不自行改）

| 参数 | 值 | 来源 |
|---|---:|---|
| `entry_band` | 10 | §8.2 L198/L220 |
| `exit_rank` | **20** | §8.2 L198/L219（**我上一版误写 600，已撤回**） |
| `interval` (k) | 3（B/D）、1（C 若按 N=1 则无意义） | §8.2 L197 |
| `exit_interval` (k_exit) | 3 | §8.3 L240 |
| `max_holdings` | 10 | §8.2 L195 |
| `cash_reserve` | **0.005** | §8.3 L229「可用现金 × 0.995」（**我上一版误写 0.0，已撤回**） |
| `lot_size` | 100 | §8.3 L230 |
| `weight_mode` | equal（B/D）；C 无分批买 | §8.2 L197 |
| `continuity` | off（B/D） | §8.2 L198 |
| `exit_tranches` | 1（B）、2（C/D） | §8.2 L198/L201 |

### 3. 与「主档 thresholds=600」的关系（必须说清，不得混用）

- **分批族（§8.2）用 `exit_rank=20`**，这是「排名 >20 即启动退出」。
- **target 主档（§4）用 `threshold=600`**（`target_size=100 + sell_buffer=500`），语义是「排名 >600 才卖」。
- **两者不是同一策略，不可互相替换**。§8.2 L219 明确解释：`exit_rank=20` 与 `entry_band=10` 构成「10 名滞后带」（对应 target 的 buy/sell buffer 思想），但数值尺度完全不同（20 vs 600）。
- **⟹ A 臂（target 100/500）与 B/D 臂（分批族）的超额不能直接比较优劣**，只能按 §8.4 第 11 条「并列报告」。

### 4. 判据（照 §8.4，不自行加严或放宽）

- **第 11 条**：分批族任何结论必须与 **3 个外部对照 + `C_batch1_n1`** 同时列出；只报分批一律视为未完成。
- **第 12 条**：`annualized_return < 0` 即该折 FAIL，**不因 `excess > 0` 放宽**（F1 主参数 −31.0%/+1.0pp 已判 FAIL）。
- **第 13 条**：主参数一阶邻域 = `A_N2_k3_equal` 与 `A_N3_k1_equal`；要求 ① 邻域超额符号与主参数一致 ② 邻域极差 ≤15pp ③ 档位排名 Spearman ≥0.5。任一条不满足 → 「批次差异是噪声」。
- **通过口径**（§8.4 L260-261）：分批族若要替代 §4 主参数成为结论，须同时满足 §5.1/§5.2/§5.4 全部十条（以该策略为主参数重算）+ 第 11–13 条。**仅「某一折超额更高」不构成通过。**

### 5. 已有实现（§8.7）

`scripts/research/staged_policy_sweep.py` 是 §8 唯一实现：
- `build_grid()` → 16 点冻结网格（实测可调用）
- `run_staged_fold()` → 单折全量跑
- `summarize_fold()` → §8.4 第 13 条
- `--summary` → 跨折汇总

调用（§8.7 L306-310）：
```bash
python -m scripts.research.staged_policy_sweep --fold F1        # 单折 19 次运行
python -m scripts.research.staged_policy_sweep --summary        # 跨折汇总
```

**⟹ 不需要新增 `strategy_factory` 接线**（那是走 `walkforward_eval` 的路径）；分批族走**独立的 sweep 脚本**，输出 `logs/walkforward/{fold}/staged_backtest.json`（§8.5）。

### 6. 「跑前冻结」的证据形态

§8.6 已声明「冻结先于数字」（2026-11-01）。因此：
- **参数无需再次冻结**——§8.2/§8.3 已是权威冻结源
- 需要冻结的是**本 note 的映射决策**（尤其 C 臂是否为新增点）
- 证据：本 note 的 commit 时间戳 + `build_grid()` 输出的 16 点哈希

### 7. 执行方案（待评审）

1. **先确认映射**（本 note 的 C 臂裁决）
2. **先跑 A / B / D 三臂**（全在 §8.2 网格内），或按 §8.5 跑**全 19 次**（更完整，但算力 19×10 折）
3. 若跑 C，单独标注为「网格外新增点」
4. 串行、独立 out-root、失败即停、`--write-ledger` 每臂
5. 第四门成本从 `ledger.jsonl` 反算（`side`/`amount`/`commission`/`stamp_tax`/`transfer_fee` 全有）

## Alternatives considered

### 1. 用 `BatchedPolicy` 类默认值当四臂参数
**落败**：类默认就是 §8.2 的值（`exit_rank=20`、`cash_reserve=0.005`），但**四臂分类（A/B/C/D）不是 §8.2 的维度（N/k/w/continuity/exit_tranches）**。直接取默认值会产出「4 个孤立点」，无法回答「分批买 vs 分批卖 vs 两者」的分解问题。

### 2. 只跑 §8.2 全 19 次，不定义四臂
**落败**：用户明确要四臂；且 §8.2 的 16 点里没有「N=1 买入 + 分批卖」这个点，无法回答 C 臂的问题。

### 3. 在 `walkforward_eval` 加 `strategy_factory` 接线跑四臂
**落败**：§8.7 明确 `staged_policy_sweep.py` 是「本章唯一实现」，走独立脚本；在 `walkforward_eval` 加接线会产生**第二条实现路径**，与 §8.7 冲突，且产物格式（`staged_backtest.json` vs `backtest.json`）不同。

### 4. 把 `exit_rank` 改成 600 以便与主档可比
**落败**（这是我上一版的错误）：**偏离预注册 §8.2**。§8.2 冻结 `exit_rank=20`；改成 600 会变成另一个策略，且 §8.4 第 11 条的「并列对照」失效。

### 5. 就地用 `cnn_wt_batch` 分支
**落败**：`git rev-list --count 419a97b..main` = 186，直接 merge 会回退大量 main 提交。分批骨架已在 main。

## Consequences

### 已确认
- 预注册 §8.2 是真实权威来源（19 次运行网格，16 分批 + 3 外部对照）
- 主参数 `A_N3_k3_equal` 事前指定
- `exit_rank=20`、`cash_reserve=0.005` 是冻结值
- §8.7 的 `staged_policy_sweep.py` 是唯一实现，走独立路径，不需要 `walkforward_eval` 接线

### 待裁决
- **C 臂是否作为 §8.2 网格外的新增点**（若不接受，则放弃 C 臂，只跑 A/B/D）
- 是否跑全 19 次（更完整）还是只跑 A/B/D 三点（算力小）

### 必须显式声明的边界
- 「6/10 提到 8/10」是**开发性对照假设，不是保证**
- 十折已反复使用，**任何通过都不构成验收**
- A 臂（target 600 语义）与 B/D 臂（分批 exit_rank=20 语义）**不可直接比较优劣**，只能并列
- C 臂若为新增点，**不得**与 §8.2 的 16 点同表比较

### 未测
- 其他 N/k/w 组合（§8.2 已覆盖 12 点，但未覆盖 N>3）
- 分批与板块上限 / 仓位设计的组合
- 跨折状态交接
