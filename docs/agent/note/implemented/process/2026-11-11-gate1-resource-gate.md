# Agent Note: 第一门资源门与 F10 待启动清单

Status: implemented — 旧 gate1 资源门已落地，expanding F10 真实退化重跑已 PASS；仅覆盖该折及固定政策

## Problem

第一门（退化逐日逐笔复现）需要跑两条完整回测臂（v2 主档 A / `tranches=1` 退化 B），
在本机 16GB 内存、单卡 8GB 且存在后台训练队列的前提下，真正的风险不是「跑得慢」，
而是**两臂在不同外部负载下运行导致产物不可比**，以及**启动瞬间资源已被别人占走导致 OOM**。

朴素的资源门有三种失败模式，都实际出现过：

1. **单次采样假通过**：训练进程的内存是爬坡的。实测连续采样 `5.00 → 4.05 → 3.61 → 3.23 GiB`
   （间隔 5s），单次采样撞在坡顶之上会判「内存充足」，随后真实运行被训练挤爆。
2. **探测失败被当作充足**：内存读取失败返回 `inf`，`inf >= 4.0` 为真，于是「无法判定」
   被悄悄变成「内存无限」。同理 GPU 探测失败被 `--allow-unknown-gpu` 当作「空闲」。
   这是 fail-open：门禁在最需要它的时候放行。
3. **GPU 判据写错口径**：本机桌面合成器（`dwm.exe`）与浏览器常驻，`utilization` 恒为 1–3%，
   按「非零即忙」判定会让门禁**永远无法通过**（等于把门写死成拒绝）。

## Decision

本 note 的资源规则适用于旧 `gate1_run.py`；新 halfyear 固定 NPZ 入口的独立 CPU 契约见
[CPU 回放资源 note](2026-11-13-halfyear-frozen-npz-cpu-contract.md)，不改变本入口的门禁。

资源门三条并列条件，**全部为「实证满足」才放行；未知一律不通过（fail-closed）**：

| 条件 | 通过口径 |
|---|---|
| 可用内存 | 3 次采样（间隔 5s）**每一次都是有限值**，且最小值 ≥ 4 GB |
| GPU | `nvidia-smi` 探测成功，且无计算进程（进程名不含 `python`/`nvcc`/`nsys`/`ncu`） |
| 并发回测 | 无其他 `walkforward_eval`/`walkforward_continuous`/`gate1_run`/`run_backtest` 进程 |

具体规则：

- `_free_memory_gb()` 探测失败返回 **`nan`**，不是 `inf`。
- `_sample_free_memory()` 的 `valid` 需要 `samples >= MEMORY_SAMPLES` **且**全部读数有限；
  非有限读数原样保留在 `readings_gb`，位置记入 `non_finite_indices`，`minimum_gb` 置 `None`。
- `_resource_snapshot()` 输出 `memory_status` / `gpu_status`（`ok`/`insufficient`/`unknown`），
  `free_memory_gb` 在未知时为 `None`，`satisfied` 只在三者实证通过时为真。
B.2 的候选集断言是三态且证据完整才通过：`band_equivalence()` 接收
`required_days`（必须覆盖的完整日集合），返回 `status` ∈ {`pass`, `fail`, `incomplete`}
与 `reason`。缺任何一天的占用事实 → `incomplete` / `missing_occupied_evidence`；
`required_days` 为空 → `incomplete` / `empty_required_days`；证据完整但有差异 →
`fail` / `candidate_set_mismatch`。run 层还要求 `band_equivalence` 非 `None` 且
`n_days_checked == band_expected_days`，否则整体 FAIL——「没检查」与「只检查了部分日子」
都不放过。

- `_skip_gate_decision()` 的豁免面**只有并发回测**这一条：
  `rejected_memory_unknown` → `rejected_memory_below_minimum` → `rejected_gpu_unknown`
  → `rejected_gpu_compute_busy` → `rejected_competitor_without_skip` → `competitor_only`。
  未知的优先级高于不足，任何未知都无法被 `--skip-resource-gate` 绕过。
- GPU 探测的 `status` 字段区分 `known`/`unknown`；`nvidia-smi` 输出无法解析也算 `unknown`。

**连续采样只降低「瞬时毛刺误判」的概率，不构成并发保护。** 3 次 × 5 秒只约束采样窗口内
约 10 秒，无法阻止第 11 秒外部队列自动起下一次训练，也覆盖不到「进程已创建但尚未占用
GPU/内存」的窗口。因此：**真实重跑必须由主会话统一排定重任务专用时段（所有者交接），
不得靠脚本采样自行判定可以抢资源。** 门禁是「不要明知故犯」的最低证据要求，不是调度器。

执行清单（命令全文、判活方式、通过判据、已知限制及 F10 完成结果）见
[F10 执行清单](../../../gate1-f10-pending-start-20261111.md)。

## Alternatives considered

- **`inf` 表示「无法判定、不阻塞」**（原实现）：`inf >= 4.0` 使未知通过，是 fail-open。
  这正是被评审指出的缺陷，撤回。
- **`--allow-unknown-gpu` 把无 GPU 当空闲**：与「GPU 条件不可豁免」直接冲突，且它和
  `--skip-resource-gate` 叠加可形成完全豁免。**已删除该开关**；探测未知只能拒绝。
- **`utilization_pct == 0` 作为 GPU 空闲判据**：桌面合成器使利用率恒为 1–3%，门禁永不通过。
  改为「无计算进程持有 GPU 上下文」，利用率与显存降级为诊断字段。
- **增加采样次数 / 加守护进程持续监控**：评审明确不要求，且不改变「外部负载可随时变化」
  的本质。保持 3 次 × 5 秒，把并发保护交给主会话排期。
- **只采样一次但要求人工确认**：人工确认没有可复核证据，且无法区分「刚刚够」与
  「正在爬坡」。保留多次采样取最小值作为最低证据。
- **把证据产物放进 `logs/gate1/` 并入库**：`logs/*` 被 `.gitignore` 忽略（仓库约定只有
  `logs/KEEP/baseline/` 入库）。改为权威文档放 `docs/agent/`，`logs/gate1/PENDING_START.md`
  只留指向它的短指针，避免两处正文漂移。

## Consequences

- 探测失败、读数非有限、采样不足、GPU 不可用，都会以明确的 `rejected_*` 原因拒绝启动；
  拒绝原因写入 `plan.json.resource_gate_decision` 与 `verdict.json`（含 `skip_reason`、
  `skip_free_memory_gb`、`memory_status`、`gpu_status`）。
- 门的正确性由 `tests/unit/scripts/test_gate1_compare.py` 覆盖：内存取最小值、部分/全部
  非有限失效、采样不足失效、psutil 缺失返回 `nan`、内存/GPU 未知与不足均不可豁免、
  仅并发回测可豁免且需显式 skip。
- **仍存在的限制**：门只在启动前采样，不能阻止启动后外部负载变化；真正的并发保护依赖
  主会话排期。小内存合成夹具（`gate1_fixture.py`）不走真实资源门，它只验证编排与比对原语，
  其输出恒带 `verdict_scope="SMOKE_NOT_GATE"`，**任何 smoke 结果都不得写成第一门 PASS**。
- **退化臂身份自证是 PASS 的必要条件**：`verdict.json.arm_identity` 要求
  「A 无工厂 / B 工厂为 `batched_degenerate` / B `policy` 存在 / B `policy_counters` 存在」
  四项全真，任一不成立即 FAIL。缺了这条，`ArmSpec` 漏传 factory 时两臂会跑同一策略、
  比对「完全一致」，产出空转 PASS（2026-11-11 首次真实运行即发生，已修）。
- expanding F10 已通过（126 日 NAV 逐位一致、162/162 成交一致、B.2 全 126 日 pass、
  身份自证通过）。结果见 [F10 执行清单 §6.5](../../../gate1-f10-pending-start-20261111.md#65-首次执行结果f102026-11-11)；
  产物原件位于 `D:\code\cnn_wt_batch\logs\gate1\`，归档位于 `D:\code\cnn_evidence\gate1_f10_20261111\`。
- 本门通过只覆盖单折，不代表十折、跨 fold handoff 或四臂通过。
