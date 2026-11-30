# 第一门真实 F10 重跑：待启动清单

状态：**已执行并通过（F10 单折，2026-11-11 06:45–06:50）**。
真实运行 ``REAL_EXITCODE=0``、``verdict=PASS``、``arm_identity_ok=true``；产物在 ``logs/gate1/``。
本文件保留「可照抄复跑」的命令全文与验收口径，供复核与后续折复用（复跑会覆盖同名产物）。

> 本文是权威版本（`docs/` 入库）。运行期副本在 `logs/gate1/PENDING_START.md`
> （`logs/*` 被 gitignore，仅作本地指针，内容与本文件一致）。
> 资源门的决策理由见 `docs/agent/note/implemented/process/2026-11-11-gate1-resource-gate.md`。

## 1. 资源门（三类条件必须同时满足；**未知一律不通过**）

| 条件 | 阈值 | 判定方式 |
|---|---|---|
| 可用物理内存 | **连续 3 次采样（间隔 5s）取最小值** ≥ 4 GB，且 3 次读数全部有限 | `_sample_free_memory()`；单次读数不用于判定 |
| GPU 上空闲 | **无计算进程持有 GPU 上下文**，且 `nvidia-smi` 探测成功 | `--query-compute-apps` 进程名不含 `python`/`nvcc`/`nsys`/`ncu` |
| 无并发回测 | 无其他 `walkforward_eval`/`walkforward_continuous`/`gate1_run`/`run_backtest` 进程 | 命令行关键字枚举（`_backtest_competitors()`） |

**内存必须多次采样取最小值**：训练进程的可用内存是爬坡的。2026-11-11 实测连续采样
`5.00 → 4.05 → 3.61 → 3.23 GiB`（间隔 5s），单次采样可能撞在坡顶之上而误判充足。门禁固定
`MEMORY_SAMPLES=3` / `MEMORY_SAMPLE_INTERVAL_SECONDS=5.0`，`plan.json.resource_gate`
保留 `free_memory_readings_gb` / `free_memory_non_finite_indices`，`free_memory_minimum_gb`
是判定值。**3 次中任一读数非有限（或采样次数不足）即整组无效**，`memory_status="unknown"`
→ 拒绝启动。

> **连续采样只降低「瞬时毛刺误判」的概率，不构成并发保护。**
> 3 次 × 5 秒只约束采样窗口内的约 10 秒，无法阻止第 11 秒外部队列自动起下一次训练，
> 也覆盖不到「进程已创建但尚未占用 GPU/内存」的窗口。**真实重跑必须由主会话统一排定
> 重任务专用时段（所有者交接），不得靠脚本采样自行判定可以抢资源。**
> 门禁是「不要明知故犯」的最低证据要求，不是资源调度器。

**GPU 判据为什么不用 `utilization_pct > 0`**：本机桌面合成器/浏览器常驻，采样恒为 1–3%，
按「非零即忙」会让门禁永远无法通过（等于把门写死成拒绝）。利用率与显存保留在
`resource_gate.gpu.gpus` 里作诊断字段，不参与 `satisfied`。
**但探测失败（`nvidia-smi` 缺失/报错/输出无法解析）是「未知」，按不通过处理**
（`gpu_status="unknown"` → `rejected_gpu_unknown`），**没有**把未知当空闲的开关。

实测（2026-11-11 00:2x，A_F8 训练在跑）：`free=3.14GB`、GPU util 69%、训练 PID 2620/17020 → 不满足。
实测（2026-11-11 00:44，训练已结束）：`free≈7.4GB`、GPU compute 空闲 → 前两条满足。
实测（2026-11-11 00:53，beta 队列启动 F8 回测 PID 10736/5512）：`free≈7.7GB`、GPU compute 空闲，
但**并发回测条件不满足** → 门正确拒绝（`exit 3`）。本条即第三条件的实证。
实测（2026-11-11 01:1x，beta 队列 B_F10 训练 PID 16588/16336 在跑）：连续 3 次采样
`3.62 / 0.96 / 0.56 GiB`，`min=0.56 GiB` → 内存条件不满足。

> 本轮仍按指令只准备，不启动真实重跑。

### `--skip-resource-gate`（默认禁止，豁免面仅一条）

**只能在「并发回测」这一条上豁免**，绝不豁免内存：

| 情况 | `--skip-resource-gate` | 结果 |
|---|---|---|
| 三条全满足 | 任意 | 启动 |
| 仅并发回测不满足 | 不传 | 拒绝（`rejected_competitor_without_skip`） |
| 仅并发回测不满足 | 传 | 启动，`skip_reason="competitor_only"` |
| **内存 < 4GB** | **传或不传** | **一律拒绝**（`rejected_memory_below_minimum`），`return 3` |
| **内存探测未知**（非有限/采样不足） | **传或不传** | **一律拒绝**（`rejected_memory_unknown`） |
| GPU 有计算进程 | 传或不传 | 一律拒绝（`rejected_gpu_compute_busy`） |
| **GPU 探测未知**（无 nvidia-smi） | **传或不传** | **一律拒绝**（`rejected_gpu_unknown`） |

`verdict.json` 除 `skip_resource_gate` 外还记 `skip_reason`、`skip_free_memory_gb`
（绕过时实测值）、`memory_status`、`gpu_status` 与完整 `resource_gate_decision`。
判定实现见 `scripts/research/gate1_run.py` `_skip_gate_decision()`。

`--allow-unknown-gpu` 已删除：它把「GPU 探测失败」当作空闲，与「GPU 条件不可豁免」冲突，
属 fail-open 后门。GPU 探测未知现在只能拒绝。

## 2. 命令全文（在 `D:\code\cnn_wt_batch` 下，tmux 会话 `gate1`）

本机 tmux 默认 shell 实测为 `pwsh`（`tmux show-options -g default-shell` →
`C:\Program Files\PowerShell\7\pwsh.exe`），因此下列命令**全部用 pwsh 语法**。
（旧版写的 `cd /d` / `set VAR=` 是 cmd 语法，在 pwsh 下会报错，已废弃。）

```powershell
# tmux 会话（起始目录是主目录，命令内显式 Set-Location）
tmux new-session -d -s gate1 -c "D:\code\cnn_wt_batch"
tmux send-keys -t gate1 "Set-Location D:\code\cnn_wt_batch" Enter

# 环境变量：Payload 用外层单引号，避免 pwsh 先展开 $env:*（双引号会发错内容）
tmux send-keys -t gate1 '$env:PYTHONPATH="."' Enter
tmux send-keys -t gate1 '$env:PYTHONIOENCODING="utf-8"' Enter

# 启动前先跑一次 dry-run 复查资源门（应输出 resource_gate_satisfied: true）
tmux send-keys -t gate1 "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m scripts.research.gate1_run --fold F10 --preds D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_fullcalendar\F10\preds.npz --out-root logs\gate1 --frozen-backtest D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_core013_fullcalendar_bt\F10\backtest.json --dry-run" Enter

# 真实两臂（A 基线 + B 退化），产物在 logs\gate1\
tmux send-keys -t gate1 "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe -m scripts.research.gate1_run --fold F10 --preds D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_fullcalendar\F10\preds.npz --out-root logs\gate1 --frozen-backtest D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_core013_fullcalendar_bt\F10\backtest.json" Enter
```

**正式执行必须在 tmux 内**（长程任务纪律）。前台直跑仅作调试兜底
（例如只看 `--help` / 小规模 `--dry-run`），不得用于真实两臂重跑：

```powershell
# 仅调试兜底：真实重跑禁止用这种前台方式
$env:PYTHONPATH='.'; $env:PYTHONIOENCODING='utf-8'
& 'D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe' -m scripts.research.gate1_run `
  --fold F10 `
  --preds 'D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_fullcalendar\F10\preds.npz' `
  --out-root logs\gate1 `
  --frozen-backtest 'D:\code\cnn_full_20260905\cnn\logs\walkforward_v2_core013_fullcalendar_bt\F10\backtest.json'
```

**禁止** `uv run`（运行纪律）。**禁止**改 `--out-root` 到 `logs/walkforward_v2*` / `logs/walkforward_d0*` /
`logs/KEEP`（脚本对 `logs/gate1` 前缀有硬校验）。

## 3. 预计耗时

- 单折（F10：126 个执行日 / 125 个收益区间 / 5199 只参与排名）
- 两臂各一次单点回测（**不是** 18 点网格）。网格单折历史实测在分钟量级；
  单点约为其 1/18，但 raw 行情按代码惰性读 parquet、公司行动/名册装配是固定成本。
- 保守估计：**每臂 3–10 分钟，两臂合计 ≤ 25 分钟**（含两次 parquet 惰性加载与 ledger 落盘）。
  首次运行还要加载 status db 与除权事件（约 1–2 分钟）。真实值以首次 `run.json` 的墙钟为准，
  本轮不预承诺。

## 4. 产物路径（全部在 `D:\code\cnn_wt_batch\logs\gate1\`）

```
logs/gate1/
  plan.json                # 输入/资源门/参数快照（dry-run 也会写）
  ledger.tsv               # 台账（退出码 + PID + 备注）
  comparison.json          # 逐日 NAV / 逐笔成交 / 逐日意图 / band 等价 / 层2 自检
  verdict.json             # PASS / FAIL + 两臂 config_hash / 冻结基线核对
  A_baseline_v2/
    nav.jsonl              # 逐日 NAV（date/nav/cash/available_cash/positions）
    orders.jsonl           # 逐单 OrderResult（cash_amount 位模式/请求股数/成交股数/状态/费用）
    ledger.jsonl           # ExecutionUpdate 全量（SUBMITTED/FILL/TERMINAL/SNAPSHOT）
    trades_raw.jsonl       # TradeEvent 全 15 字段（含 skipped/locked）
    result/                # ResultStore：manifest.json / metrics.json / trades.parquet
    run.json
  B_degenerate_tranches1/  # 同上，策略为 tranches=1/exit_tranches=1
```

## 5. 判活方式（禁止只用 `pane_dead`）

```powershell
# 真实 PID：命令行必须同时命中 gate1_run 与 --fold F10
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*gate1_run*' } |
  Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine

# 进度：两臂日志行 + 产物文件增长
Get-ChildItem D:\code\cnn_wt_batch\logs\gate1 -Recurse -File | Select-Object FullName,Length,LastWriteTime
Get-Content D:\code\cnn_wt_batch\logs\gate1\*.json -Raw -ErrorAction SilentlyContinue
```

判活判据（全部满足才算在跑）：① 上表命中至少 1 个 PID 且创建时间与本次启动一致；
② 进程 CPU 时间在增长（`(Get-Process -Id <pid>).CPU` 两次采样递增）；
③ `logs/gate1/<arm>/` 下有文件写入时间推进。

退出码：`0` = PASS，`1` = 比对 FAIL，`2` = 输入缺失，`3` = 资源门拒绝（未跑）。
每个真实运行的退出码必须补写进 `ledger.tsv`（列 `exit_code` / `pid`）。

## 6. 通过判据（冻结 note E 第 1 门，不可打折）

- `verdict.json.verdict == "PASS"`，其 `comparison.ok == true`；
- `comparison.nav.ok == true`：逐日 NAV **IEEE-754 位模式**逐日相等（`n_nav_mismatch == 0`）；
- `comparison.trades.ok == true`：`LAYER2_FIELDS` 15 字段多重集完全相等（含重复计数）；
- `comparison.intents.ok == true`：逐执行日买入候选集与卖出判定（标的 + 请求股数）相同；
- `comparison.band_equivalence.status == "pass"`：B.2 运行期断言（前 10 名 vs 前 100 名截断后相同），
  且 `n_days_checked == band_expected_days == n_days_required > 0`、`missing_days == []`。
  `status` 三态严格区分：`pass` / `fail`（证据完整但有差异）/ `incomplete`（缺日、要求日为空、
  未覆盖）。`band_equivalence` 为 `null`（`band_error` 记录原因）一律整体 FAIL——
  「没检查」与「只检查了部分日子」都不算通过；
- `comparison.layer2_self_check` 两臂都 `ok == true`（旁路采集无损）；
- `baseline_check.ok == true`：A 臂 `total_return` 与冻结 `primary.target.total_return` 相等，
  `annualized_return` 与冻结 `annualized_return_engine` 相等。

`comparison.orders_diagnostic` 是**诊断字段、不进门禁**：它比较逐单买入现金预算的
IEEE-754 位模式。预算差异若未改变股数，按冻结判据不算失败，但必须在归因里按
B.3 #4（预算分母）/#5（同日多单现金竞争）逐条说明；若股数因此改变，会先在
`trades`/`intents` 上表现为 FAIL。

任一不满足即 FAIL，必须按冻结 note B.3 的 13 条逐条归因，**不得**写成「分批的效应」。

## 6.5 首次执行结果（F10，2026-11-11）

| 项 | A 臂（v2 主档） | B 臂（tranches=1 退化） |
|---|---|---|
| config_hash | `05a0fba47490aa7b3771f730269940f51abef387` | `de1b3a8168825fa970a8b3978bbaa9d170ef3636` |
| annualized_return | 0.09729578268921402 | 0.09729578268921402 |
| total_return | 0.04953032011599978 | 0.04953032011599978 |
| n_trades | 162 | 162 |

> 冻结 `backtest.json` 的 `excess=-0.31073235283316825` 是 `annualized_return_declared_periods`
> 口径（0.098111…）减基准；本表 `annualized_return` 是 engine 口径（125 期，0.097296…），
> 与 `primary.target.annualized_return_engine` 逐位一致。两者不是同一分母，不可混用。

比对结果（`logs/gate1/verdict.json`）：

- `nav`：126 日、`n_nav_mismatch=0`（另做独立复核：126 日 NAV IEEE-754 位模式全等）；
- `trades`：162/162，`left_only=0`、`right_only=0`（15 字段多重集）；
- `intents`：64 个执行日、买 82 / 卖 80、`n_mismatch=0`；
- `band_equivalence`：`status=pass`、`n_days_checked=126 = n_days_required=126`、`missing_days=[]`；
- `orders_diagnostic`（诊断、不进门禁）：162/162，预算位模式一致；
- `baseline_check`：`total_return` 与 `annualized_return_engine` 对冻结产物 0 差异；
- `arm_identity_ok=true`：A 无工厂、B 工厂为 `batched_degenerate`、B `policy` 与
  `policy_counters` 均存在（B `buy_order_count=82`、`sell_order_count=70`、
  `episode_closed_after_flat=70`）。

**过程中两次失败运行均如实记录**：第 1 次 `ArmSpec` 漏传 factory 导致两臂同跑基线
（空转 PASS，产物改名 `INVALID_run1_*`）；第 2 次 `arm.factory.policy` 取错对象
（`AttributeError`，无产物）。第 3 次为有效结果。

## 7. 已知限制（不因本轮准备而改变）

- 单折通过 **只覆盖该折**，不代表十折、跨 fold handoff 或四臂通过；
- **合成夹具（`gate1_fixture.py`）的输出恒带 `verdict_scope="SMOKE_NOT_GATE"`**：
  它只验证编排与比对原语可跑通，不是第一门判据。smoke 里的 `band_ok=true` 只是
  「这组极小数据上比对函数自洽」，不得写成第一门 PASS，也不得替代真实 F10 运行。
  夹具不接公司行动、不含真实涨跌停/停牌/最低佣金约束；
- `dividend_tax_status="pretax"`、ST 稀疏表、行业 PIT 前视等门禁**不因本门通过而解除**。
