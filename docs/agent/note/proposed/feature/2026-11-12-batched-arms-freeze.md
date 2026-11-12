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

### 5.1 ⚠ 开四臂前**必须**的前置代码改动（比 C 臂裁决更硬）

**`staged_policy_sweep.py` 当前只服务 D0 八折，无法直接在 half_year 十折上跑。** 实测 4 个硬绑定：

| # | 阻塞 | 证据（实测） |
|---|---|---|
| **S1** | **折表是 D0 八折** | L64 `from scripts.research.walkforward_folds import get_fold`；L398 `from ... import ACCEPTANCE_FOLD_NAMES`；L402 `for name in ACCEPTANCE_FOLD_NAMES`；L410 `summary["missing_folds"] = [...]` |
| **S2** | **argparse 无 `--fold-set` / `--train_protocol`** | `_build_parser()` 实测 9 个选项：`--fold`/`--summary`/`--parquet`/`--out-root`/`--preds`/`--index-dir`/`--only`/`--no-verify-horizon`（+`-h`）。**无折集/协议参数** |
| **S3** | **checkpoint 路径写死 D0** | L93 `checkpoint=f"logs/walkforward/{fold_name}/run_s42/best_model.pth"`；L190 `or fold_dir / "run_s42" / "best_model.pth"` |
| **S4** | **默认 out-root = D0 产物目录，且旧产物已存在** | L204 `out_root: str = "logs/walkforward"`；L376 `p.add_argument("--out-root", default="logs/walkforward")`。**实测 `logs/walkforward/F1..F8/staged_backtest.json` 8 个文件全部存在**（F1 27,496 B @ 2026-11-01 19:37:32；F8 27,450 B @ 19:43:58） |

**若不改而直接跑，会产生三个后果**：
- **(a) 用 D0 折窗**（F1–F8，2013 起 training，非 half_year 半年窗）
- **(b) 读错 checkpoint 路径**（half_year 权重在 `logs/walkforward_v2_halfyear/{fold}/run_s42/best_model.pth`，不在 `logs/walkforward/{fold}/...`）
- **(c) 写进已有 D0 产物目录，覆盖 2026-11-01/11-02 的旧 staged 证据**

**需要的参数化（前置改动清单）**：

| 改动 | 内容 | 零漂移要求 |
|---|---|---|
| **P1** | 新增 `--fold-set {d0,v2}`，默认 `d0` | 默认走 `walkforward_folds`（D0），行为不变 |
| **P2** | 新增 `--train_protocol {expanding,half_year}`，默认 `expanding` | D0 无此概念，默认值不得改变 D0 结果 |
| **P3** | 新增 `--checkpoint-root`，默认 `logs/walkforward` | D0 路径不变 |
| **P4** | `--out-root` **保持默认 `logs/walkforward` 但加写保护**：若目标 `staged_backtest.json` 已存在且未显式传 `--allow-overwrite` → **拒绝**；half_year 必须传独立根（如 `logs/walkforward_v2_halfyear_staged`） | 新增保护不得阻止 D0 首次运行 |
| **P5** | 折表选择：`fold_set=="v2"` 时用 `walkforward_folds_v2` 的十折 + `folds_v2_for_protocol(train_protocol)` | 默认 `d0` 路径不变 |
| **P6** | `--summary` 的 `missing_folds` 分母随之切换（v2 十折 vs D0 八折） | 同上 |

**目录身份拒绝（必须）**：
- 若 `fold_set=v2` 且 `out_root` 解析后等于 `logs/walkforward`（D0 默认根）→ **raise**
- 若 `fold_set=d0` 且 `out_root` 指向 half_year 根 → **raise**
- 参照 `protocol_identity.assert_out_root_writable` 的既有模式

**旧产物写保护（必须）**：
- 对 `logs/walkforward/F1..F8/staged_backtest.json`（8 个既有文件，2026-11-01）**一律拒绝覆盖**，除非显式 `--allow-overwrite` 且打印警告
- 理由：它们是 §8.6「试算与冻结声明」时代的 D0 产物，属历史证据

**⟹ 结论**：**在改完 P1–P6 之前，分批族不能在 half_year 十折上跑。** 这是开四臂前**真正的前置代码改动**，比 C 臂裁决更硬——C 臂只是「跑不跑一个网格外点」，P1–P6 是「能不能跑」。

### 5.2 不需要 `strategy_factory` 接线（这条仍成立）

分批族走**独立的 `staged_policy_sweep.py`**，不经过 `walkforward_eval.backtest_fold`。因此：
- **不需要**在 `walkforward_eval` 加 `strategy_factory`/`batched_policy` CLI
- **不需要** `arm_identity.json` sidecar（分批族的臂身份天然由 `staged_backtest.json` 的 `staged` 段 + `--only` 参数决定）
- 产物格式是 `staged_backtest.json`（§8.5），不是 `backtest.json`

（这与 §8.7「本章唯一实现」一致。）

### 6. 「跑前冻结」的证据形态

§8.6 已声明「冻结先于数字」（2026-11-01）。因此：
- **参数无需再次冻结**——§8.2/§8.3 已是权威冻结源
- 需要冻结的是**本 note 的映射决策**（尤其 C 臂是否为新增点）
- 证据：本 note 的 commit 时间戳 + `build_grid()` 输出的 16 点哈希

### 7. 执行方案（待评审）

**前置条件（硬阻塞，必须先做）**：
1. **先完成 §5.1 的 P1–P6 参数化改动**（`--fold-set`/`--train_protocol`/`--checkpoint-root`/写保护/折表切换/summary 分母），含单测：默认 `d0` 路径逐位零漂移、v2 折集能正确取十折、旧 `staged_backtest.json` 拒绝覆盖。**未完成前不能开跑。**

**待**用户/评审**裁决的两项**（本 note 不预设答案）：
1. **C 臂**：作为 §8.2 网格外新增点（显式标偏离、不同表比较），还是放弃（只跑 A/B/D 三臂）？
2. **范围**：**跑全 19 次**（§8.5 要求「不得只落盘最好的几档」，最完整，算力 19×10 折）**还是只跑 A/B/D 三点**（算力小，但**不满足 §8.4 第 11 条的对照组并列要求**，因缺 `C_batch1_n1` 与另两个外部对照）？

> **注意**：§8.4 第 11 条明确要求「分批族任何结论必须与 3 个外部对照及 `C_batch1_n1` 同时列出；只报分批、或用不同口径的旧数字替代对照，**一律视为未完成**」。因此「只跑 A/B/D」在**取证完整性**上不成立；若要缩小范围，必须同时声明「本次不做 §8.4 第 11 条判定」。**本 note 不替评审做这个取舍。**

**执行步骤（裁决后）**：
3. 串行、独立 out-root（`fold_set=v2` 时必须非 `logs/walkforward`）、失败即停
4. 每臂/每点 `--write-ledger`（第三门占用并集需要）
5. 第四门成本从 `ledger.jsonl` 反算（`side`/`amount`/`commission`/`stamp_tax`/`transfer_fee` 全实测存在）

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
