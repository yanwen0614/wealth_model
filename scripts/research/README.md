# 研究脚本与证据索引

本清单记录显式研究工具及其当前状态。没有一个条目是默认生产 backtest 入口。

## half_year 多 seed 准备

`halfyear_seed_study` 仅提供 `plan` 和 `ensemble`，不会启动训练、推理或账户回测。
输出根限于本 checkout 的 `tmp/halfyear_seed_study` 子树，generation 必须是全新简单名称。
调用方只消费含 `COMPLETE.json` 的完整 generation。

```powershell
python -m scripts.research.halfyear_seed_study plan --snapshot <40位H> --input-manifest tmp/input.json --generation study1
python -m scripts.research.halfyear_seed_study ensemble --parents-manifest tmp/parents.json --generation ensemble-f1
```

`input.json` 是独立 study 输入声明，至少有 `parquet` 路径。旧 SHA 应标 `reused`；
工具对声明文件的 SHA 不代表对源 parquet 的新鲜验证。计划固定 30 train、30 infer、
40 eval 节点；90 个接口 stage-ready，10 个 ensemble eval 因多父 consumer 未实现而 blocked，
全部 `execution_ready=false`。推理 batch256/workers0/cuda 是研究提案值。

`parents.json` 包含 `snapshot`、`fold`（如 F1）、`parents`（固定三项 seeds 42/123/2024），
以及 `input_manifest.parquet_identity`（与三份 run_identity.parquet 对象严格相同的声明）。
源输入仍标 `not_fresh_full_validated`；此命令不读取大 parquet 作新鲜全量验证。
每项含 `seed` 与实际文件路径 `npz/meta/checkpoint/config/run_identity`，
以及 `hashes` 对象，五个同名键值为各文件 SHA256。建议使用绝对路径。
现有 meta 中的 `checkpoint` 必须可沿 meta 祖先目录解析到该父 checkpoint。
快照来自 run_identity.git_head；fold_set 位于 train_identity/run_identity；
F80 列序与 centers 来自 config，不要求旧 meta 存在这些顶层键。
三份 NPZ 按 canonical path、device/file_id 与 samefile 去重；未知物理身份拒绝，
独立文件具有相同内容 SHA 则允许。meta 的 parquet/parquet_size 须绑定训练及 study
输入声明，源相对路径以 checkout 根解释，并记录 access/canonical 关系；不读取大源文件。
标签计数、partial/complete、信号首末日、逐日计数及唯一信号日数均由 NPZ 重算后核对。
`halfyear_seed_science_v1` 在 plan/节点/ensemble meta 写入完整科学配置及 SHA256。
主档模型锁定 256/8/4/128、kernels[1,3,5,7,10]、dropout0.3 和所有相关 head/task/loss
开关；逐父与冻结配置比较，未知科学配置键也拒绝。实际完整字段见产物 `science.payload`。
集成产物 `kind=seed_ensemble`，完整保留三父路径、哈希、seed、等权及键集哈希，
不提供单 checkpoint 字段。旧协议 consumer 会明确拒绝该类型，尚不能执行 ensemble eval。

`walkforward_eval --backtest --target-only` 仅调用 target100/sell500 一次，
默认关闭；输出 `evaluation_scope=target_primary_only` 和缺失覆盖列表。
它保留现有协议/税守卫，summary/preflight 拒绝按全网格解释这类产物。
研究任务未运行；科学协议与待执行门见
[Agent Note](../../docs/agent/note/proposed/process/2026-11-13-halfyear-seed-study.md)。

## half_year 单折退化门（默认F1）

`halfyear_gate1_run.py` 提供单折 `v2/half_year` 的 A target vs A_deg/band10。
既有 G-A 的1折PASS只覆盖F1；结果与范围见[单折报告](../../docs/research/halfyear_gate1_f1_20261113.md)，
角色定义见[开发协议](../../docs/agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md)和[实现身份](../../docs/agent/note/proposed/feature/2026-11-13-batched-implementation-identity.md)。

默认 dry-run，仅校验 schema/路径/字节身份，不运行账户。Python CLI 仅允许
`--fold F1..F10 --fold-set v2 --train-protocol half_year`；没有 `--all`、任意 `--out-root` 或 band 参数。
非F1须绑定 `--study-plan` 的本折generation和完整输入身份，缺失或漂移即拒绝。
真实执行须显式 `--execute`（PS 为 `-Execute`），并使用全新 generation，不能复用 dry/旧错误目录。

```powershell
$tree = (git rev-parse --show-toplevel).Trim()
$sourceRepo = 'D:\code\cnn_full_20260905\cnn'
$env:PYTHONPATH = $tree
$generation = 'f1_gate1_dry_' + [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0,8)
& "$tree\scripts\research\halfyear_gate1_launch.ps1" `
  -Preds "$sourceRepo\logs\walkforward_v2_halfyear_fullcalendar\F1\preds.npz" `
  -SourceRepo $sourceRepo -Generation $generation `
  -RawMarketDir 'Z:/dev/kline/day' -StatusDb 'Z:/dev/quant_data_dev.db' `
  -IndexDir 'Z:/prd/kline_index/day' -PythonExe "$sourceRepo\.venv\Scripts\python.exe"
```

在目标执行树内运行上述例子；`--execute` 必须使用 clean 执行 tree。`SourceRepo` 是相对 checkpoint/训练身份的只读解析根，
可指向仅带无关 MEMORY/HISTORY 改动的主仓；其改动与执行 tree 的 clean 门分开。已有本地 `.venv` 时 launcher 优先使用它，须确认与指定主环境一致。
执行固定 CPU/frozen-NPZ/model-inference=false；GPU 查询仅诊断，不写 idle。
原有三次有效内存采样最小值至少 4 GiB、可读进程信息且无竞争入口、输入身份与锁等门仍有效，无 skip 开关。

StatusDb 传有效绝对 drive locator（如 Z:），不自行换成 UNC 或带 URI 元字符的路径。
consumer access 与 canonical 身份分开；输入 manifest/锁保留物理身份，消费和漂移检查验证映射未变。
真实长任务经 tmux 后台、显式进入执行 tree 并保留退出 pane；stdout/stderr 与 launcher 台账位于
`<tree>/tmp/halfyear_gate1_launch/<generation>`，账户及比较证据位于 `<tree>/tmp/halfyear_gate1/<generation>`。
真实 child 退出码只读取 launcher 持有进程对象写出的 `launcher.json`；pane 状态不能替代它。

## 滚动验证（walkforward）工具链

单折band10四臂开发比较由 `four_arm_run.py` / `four_arm_launch.ps1` 提供，默认F1、dry-run。
F1沿用原引用检查，显式execute后按A→B→C→D串行；新树的代码漂移不会自动继承旧F1证据。
F2–F10须提供 `--study-plan`、本折 `--gate1-reference` 及 `--gate1-manifest-sha256`。
默认只读复用本折G-A的完整A，运行B→C→D；显式 `--replay-a` 必须与54次账户计划一致。
不支持band100或任意输出根；产物分别位于 `tmp/four_arm/<generation>` 与 `tmp/four_arm_launch/<generation>`。
冻结范围、五项政策计数及费用/场景覆盖定义见[band10 执行 note](../../docs/agent/note/implemented/feature/2026-11-13-four-arm-band10-run.md)。
固定F1真实四臂已完成，结果见[完整报告](../../docs/research/halfyear_four_arm_f1_band10_20261114.md)；采集完整不等于收入验收，D本折超额为负，G-C未观察场景仍未验证。

`four_arm_study.py plan --input <descriptor.json> --generation <new>` 只生成固定计划，
`summary --input <index.json> --generation <new>` 只读40格证据；均不启动账户，产物仅 `tmp/four_arm_study/<new>`。
descriptor包含 `study_id/f1_generation/f1_coverage/a_mode/inputs/core/execution_files/source_identity/benchmark`：
inputs精确F1–F10，每折含fold、seed、完整science、run_settings、training_head及五类artifact的path/SHA；
source_identity包含共享files与逐折fold_codes/fold_files，core含版本、源码、wheel与依赖指纹。
benchmark包含固定symbol=000300.SH、source_path/source_sha256及snapshot_path/snapshot_sha256；副本必须与registry中的真实指数源SHA一致。
读取时按声明test窗全体指数交易日重算基准（n−1、242），并核对报告曲线/取值及excess；不使用策略anchor/buffer或自报annual作信任源。
execution_files必须覆盖规定的完整消费文件集合，并核对实际记录提交的文件内容。
源码记录保留raw SHA及CRLF→LF规范关系；新generation的source_snapshot/source_identity随manifest封存，避免历史引用依赖临时checkout。
f1_coverage为 `null` 时F1格不完整；显式提供原c5 generation的manifest_sha256和code_identity_sha256，才进入精确来源核验。
summary索引为 `{plan: <plan.json>, references: {"F2:B": {root: <generation>, manifest_sha256: <SHA>}, ...}}`。
新折generation须持有完整study_plan、generation plan、runtime、ResultStore和本折成功G-A引用；汇总重新对账原始证明，不信任单独PASS声明。
收益/回撤/换手按core0.1.3主窗NAV与主窗成交重算，并同时核对ResultStore、run及report；buffer快照和成交不混入main指标。
缺失/失败格不缩分母，全部四臂与逐折差值同时报告，证据完整性和经济判据分开。
范围、复用约束及真实源清单前提见[逐折执行决策](../../docs/agent/note/implemented/feature/2026-11-14-four-arm-folds.md)。

按预注册 `docs/research/walkforward_prereg_20261101.md` 实现，四步流水线。

> **协议偏离（必读）**：预注册 §2（`walkforward_prereg_20261101.md:20-22`）规定的是
> `expanding window`（`train` 自 2013-01-01 起膨胀）。D0 实际执行的是
> `--train_protocol half_year`（每折训练窗 = `train_end` 前 6 个完整日历月），
> 授权来自 `docs/research/NEXT_EXPERIMENT_PLAN.md` §8.1，说明见
> `docs/research/d0_halfyear_20261106.md`。因此「预注册 expanding + 当前 D0 数据」
> **从未执行**；现存 expanding 产物在 `logs/walkforward/`，用的是旧 parquet
> `...26c3db036a26`（含前视），**不可与当前 D0 对比**。
> `walkforward_folds.py` / `walkforward_train.py` 的 `--train_protocol` 默认值仍是
> `expanding`，跑 D0 必须显式传 `half_year`。

**当前数据契约（D0）**：`config/defaults.py` `DEFAULT_PARQUET` =
`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`
（12,404,539 行 × 70 列，股本 as-of 修复版：`TOT_SHARE` 按 `max(公告日, 变动日)` 可知，
首条记录前 NaN）。各脚本 `--parquet` 缺省即指向它，**无需显式传路径**。

> 历史版本 `Z:/dev/train_data_pit/...e4b4814f0786.parquet` 的 `TOT_SHARE` 按变动日生效，
> 公告滞后最长达 961 天，**不得用于新验收**。

| 脚本 | 作用 | 主要产物 |
|---|---|---|
| `walkforward_folds.py` | **D0 折集**定义与一致性校验（`train_end < val_start <= val_end < test_start <= test_end`）；纯定义，不训练不读数据 | `logs/walkforward/folds.json` |
| `walkforward_folds_v2.py` | **v2 折集**定义与一致性校验：10 折、test 覆盖 `2020-10-01~2025-09-30`、`MIN_PASS_FOLDS_V2=8`、`D0_TO_V2={F1..F8→F3..F10}`。`FOLDS_V2` 常量是 expanding 历史身份（`TRAIN_START_V2=2015-07-01`）；`folds_v2_for_protocol("half_year")` 派生半年训练窗（`train_start=half_year_train_start(train_end)`），val/test 与 expanding 逐位相同 | 终端表（`--protocol` 可打印两套窗） |
| `walkforward_sample_counts.py` | 训练样本量实测（不训练、不读特征）；`--fold-set` 选折表，`--protocol` 对 d0 与 v2 均生效 | `--out` 指定 JSON（缺省打印终端表） |
| `walkforward_train.py` | 按折训练单模型；早停指标为 val RankIC（非 `Trainer` 的 val loss）；`--all` 串行跑全折；支持 `--fold-set` | `logs/walkforward{,_v2}/F{k}/run_s{seed}/`（`best_model.pth` / `config.json` / `epoch_metrics.json` / `run_identity.json`） |
| `halfyear_seed_study.py` | `plan` 生成固定三 seed × 十折的 100 节点计划；`ensemble` 严格校验三父并平均 exp_ret；不启动外部进程 | 新独立 `tmp/halfyear_seed_study/<generation>/` |
| `walkforward_eval.py` | 导出 test 窗 preds 并跑 §4 参数网格；`--target-only` 只跑主档且不供 full summary；`--summary` 计算 §5 十条判据；`--fold-set` 分档阈值与 #7/#8 口径（#8 在 v2 用平均秩 Spearman + 留一法，D0 保持跨折均值含本折 + 序位秩） | `F{k}/preds.npz` / `preds_meta.json` / `backtest.json`，`summary.json` |
| `walkforward_actions.py` | 原始价执行上下文：ST 名册（`history_status`）、除权参考价（`forward_factor` 观测跳变）、公司行动（`dividend` 表）；因子跳变只作异常检测——表内比例冲突的事件**隔离**（`isolated_events`），不生成权益。现金分红为**税前**（未实现股息红利差别化个税），比例量化误差 0.005/股 ⇒ 100 股最多 0.5 股。`history_status` 是**异常事件子集 + per-code touch 水位**，缺行不可解释为正常；名册覆盖与门禁口径见 `docs/research/state_gate_20261105.md` | 由 `walkforward_eval` 写入 `backtest.json` 的 `execution` 段 |
| `walkforward_period.py` | 逐折全期拼接：`matched`（策略与基准都只用实际预测窗）与 `continuous`（基准连续持有、策略用逐折账面 NAV 连乘、空档按 0 收益）双口径 + 折间空档 + 首尾边界 + 对账残差。**逐折连乘不是连续账户**：输出显式标注 `strategy_basis`，不称可部署全期收益 | `logs/walkforward/period_summary.json` |
| `walkforward_continuous.py` | **连续账户**：一次引擎调用跑完 F1–F8，折边界只切换 preds 日期来源，账户状态（现金/持仓/冻结/成本）全程连续，折间不重新注资、不把余仓当现金；逐折切片取同一份快照序列，`strategy_span` / `benchmark_strategy_span` 同日对齐，结算缓冲期单列 `settlement_window_return` | `logs/walkforward/continuous_account.json` |
| `staged_policy_sweep.py` | 分批策略族 §8.2 全网格：16 个内部分批策略（A 档 12 + B 档 3 + C 档退化 1）+ 3 个外部对照 = 19 次运行，逐日持仓峰值复核 | `F{k}/staged_backtest.json`、`staged_summary.json` |
| `early_stop_metric_diagnosis.py` | 只读既有产物，测 val 期指标与 test 年化的 Spearman（n=8 精确置换 + Bonferroni）；给出 best-epoch 与 epoch 级两种口径、替代指标（`t1/t10/t100/head_rev/十分位单调性`）与留一稳健性 | 终端表（无落盘） |
| `f1_execution_attribution.py` | F1 单折执行路径归因：固定同一份 `preds.npz`，按 价格基准 × 费用口径 × 期末清算 跑 A/B/C（任务指定）与 D/E/H（补充正交格）；记录首笔成交分叉日账务、逐日收益差分解（持仓选择/同名收益差/残差）、拒单、封板成交审计、公司行动暴露与终值分项 | `tmp/f1attr/attribution.json` |
| `v2_pipeline.py` | v2 协议全流程编排（预注册 `docs/research/walkforward_prereg_v2_20261109.md`）：`select-cap`（按 §4.4 只读 val 与算力成本选 cap，禁止读 test 窗）→ `train`（逐折串行）→ `infer`（完整日历）→ `backtest`（主口径 / `--with-st-filter` 独立目录）→ `continuous` → `neighborhood`（§6.1 阈值邻域）→ `summary`（#1–#10）；每阶段幂等，`status` 只读进度，`all` 在 cap 未定选时直接退出 | `logs/v2_cap_selection.json`、`logs/walkforward_v2*` |
| `run_fingerprint.py` | 源码 + 环境指纹快照（`FINGERPRINT_VERSION="v1"`、`SOURCE_FILES` 共 22 个文件）：逐文件 sha256 + `git_head` / `git_dirty` + Python/依赖/GPU；`write_fingerprint` 落 `source_fingerprint.json`，`verify_fingerprint` 重算比对（缺文件记 `missing`，不抛错） | `<out_dir>/source_fingerprint.json` |

**折集选择 `--fold-set {d0,v2}`**：`walkforward_train.py` / `walkforward_eval.py` /
`walkforward_fullcalendar.py` / `walkforward_sample_counts.py` 均支持，**默认 `d0`**（既有 D0 行为不变）。

- `d0`：`walkforward_folds.py` 的 10 折（`TRAIN_START=2013-01-01`，验收只用 F1–F8，F9/F10 为诊断折）；
  产物根 `logs/walkforward*`；判据阈值 7/8、#7 用一阶邻居、#8 用「跨折均值含本折」。
- `v2`：`walkforward_folds_v2.py` 的 10 折（**10 折全为验收折**），支持两套训练窗协议：
  - `expanding`（默认，历史身份）：`train_start=2015-07-01` 膨胀到 `train_end`；产物根 `logs/walkforward_v2*`；
  - `half_year`：`train_start=half_year_train_start(train_end)`（`train_end` 前 6 个完整日历月），
    `val`/`test` 与 expanding 逐位相同；产物根整体切到 `logs/walkforward_v2_halfyear*`（与 expanding 完全隔离）。
  两套协议判据阈值同为 8/10、#7 用显式阈值局部带、#8 用留一法且要求 10 折齐备。
- 两套协议的指标**不可混用、不可换算**；除同 test 窗配对比较外不得混列一张对比表。

> **`walkforward_continuous.py` 无 `--fold-set`**：其 `fold_slices` 标签与 `benchmark_declared_span`
> 恒为 **D0 折表口径**（D0-F1…D0-F8 ≈ v2 的 F3…F10；声明窗 2021-10-01~2025-09-30）。
> 跑 v2 连续账户时 `v2_pipeline.py` 会在产物里写 `fold_set_caveat` 并在 stdout 告警；
> **v2 的基准只能引用 `benchmark_strategy_span`（与策略同起止），不可用 `benchmark_declared_span`**。

## 当前 D0 标准入口（验收口径）

**两套推理路径必须区分**，否则会重现「少 11 个交易日」的截尾错误：

| 路径 | 脚本 | 覆盖 | 用途 |
|---|---|---|---|
| **完整日历（D0 标准）** | `walkforward_fullcalendar.py` | 声明窗全交易日（F1 119 日、F5 118 日…） | **验收/判据/连续账户** |
| 标签耦合（历史路径） | `walkforward_eval.py` 默认推理 | 仅 `require_labels=True` 可覆盖日（F1 108 日） | 仅供对照，**不可与冻结 D0 比** |

D0 标准命令：

```bash
# 1) 训练：必须带 half_year 协议（6 月训练 / 6 月 val / 6 月 test；val RankIC 早停）
#    统一 bs1024 + workers 4 + lr 1.2e-3 跑满 GPU 利用率（launch-bound，bs256 只有 ~37% util；
#    lr 按 linear scaling 从 3e-4 放大 4x）。改 bs 后不可与历史 bs256 结果直接比较。
#    --fold 逐折执行，或用 --all 串行跑 F1..F8
uv run --project . python -m scripts.research.walkforward_train \
    --fold F1 --seed 42 --train_protocol half_year \
    --batch_size 1024 --num_workers 4 --lr 1.2e-3 \
    --out-root logs/walkforward_d0
uv run --project . python -m scripts.research.walkforward_train \
    --all --seed 42 --train_protocol half_year \
    --batch_size 1024 --num_workers 4 --lr 1.2e-3 \
    --out-root logs/walkforward_d0
#    注意 --all 会跑 F1..F10（含诊断折 F9/F10）；验收判据只取 F1–F8
#    历史 `logs/walkforward_d0/*/run_s42/config.json` 记为 bs256 / lr 3e-4 / workers 2，属旧协议

# 2) 完整日历推理（require_labels=False，覆盖到声明窗结束日）
#    须在 8 个检查点都存在后执行
uv run --project . python -m scripts.research.walkforward_fullcalendar \
    --folds F1 F2 F3 F4 F5 F6 F7 F8 \
    --old-root logs/walkforward_d0 --run-dir run_s42 \
    --out-root logs/walkforward_d0_fullcalendar --batch_size 1024 --num_workers 0

# 3) 八折回测（吃完整日历 preds，落 §5 判据所需的 grid）——逐折执行
uv run --project . python -m scripts.research.walkforward_eval \
    --fold F1 --backtest \
    --preds logs/walkforward_d0_fullcalendar/F1/preds.npz \
    --out-root logs/walkforward_d0_fullcalendar_bt

# 4) 连续账户（折间不重置资金；折边界只切信号来源）
#    必须显式给 8 个完整日历 preds 与独立 out-root：
#    默认 --out-root logs/walkforward 会去读 logs/walkforward/F1..F8/preds.npz（旧路径）
uv run --project . python -m scripts.research.walkforward_continuous \
    --preds logs/walkforward_d0_fullcalendar/F1/preds.npz \
            logs/walkforward_d0_fullcalendar/F2/preds.npz \
            logs/walkforward_d0_fullcalendar/F3/preds.npz \
            logs/walkforward_d0_fullcalendar/F4/preds.npz \
            logs/walkforward_d0_fullcalendar/F5/preds.npz \
            logs/walkforward_d0_fullcalendar/F6/preds.npz \
            logs/walkforward_d0_fullcalendar/F7/preds.npz \
            logs/walkforward_d0_fullcalendar/F8/preds.npz \
    --out-root logs/walkforward_continuous_fullcalendar
```

> **`walkforward_continuous` 的默认值陷阱**：`--out-root` 缺省 `logs/walkforward`，
> 且 `--preds` 缺省按 `out-root/F1..F8/preds.npz` 取——那是**标签耦合旧路径**。
> D0 口径必须显式传 8 个完整日历 preds，并指定独立 out-root，否则会读错缓存
> 或覆盖旧产物。

> `--run-dir` 缺省为 `run_s42`，非 42 种子用 `run_s<seed>`。

**历史/辅助命令**（非 D0 验收口径）：

```bash
# dry-run 校验参数装配
uv run --project . python -m scripts.research.walkforward_train --fold F5 --dry-run
# 标签耦合路径（仅供对照；注意它默认产出 108 日而非 119 日）
uv run --project . python -m scripts.research.walkforward_eval \
    --fold F5 --run logs/walkforward/F5/run_s42/best_model.pth
# 逐折全期拼接（matched / continuous 双口径，非连续账户）
uv run --project . python -m scripts.research.walkforward_period --mode target
```

**收益口径**：每次回测的 `account_evaluation["total_return"]` 是**账面 NAV 总收益**
（含未实现持仓市值），本身正确。`CnnBacktestOutcome.account_semantics` 另给分项：
`nav_total_return` / `cash_only_total_return` / `realized_pnl` / `cash_balance` /
`unrealized_market_value` / `stale_marks`（距最后有效收盘天数）/
`delisted_or_suspended`（估值日无有效 bar）/ `missing_marks`（被剔除出 NAV）。
「NAV 与现金的差额」只能称账面−纯现金口径差，**不是虚增收益**；
`end_state.carry_policy="carried_positions_not_converted_to_cash"` 表明余仓按股票携带。

`--backtest` 默认 `--price-basis raw`：成交价/估值/整手/涨跌停网格全部取原始价
`Z:/dev/kline/day`，并接 ST 名册与公司行动账务。`--price-basis adjusted` 复现旧后复权
链路，仅供口径对照，**不可用于验收**（后复权的分网格与原始价格网格不等价，
F5 实测旧链路有 371 个 code-day 原始已封板却被放行）。

提速开关（默认全关，是否启用记入 `run_identity.json`）：`--loss_on_device` 把 criterion 搬到训练设备，
消除每步 loss 的 D2H/H2D 往返，单步 loss 与 CPU 路径逐位一致；`--batch_size` 提高单步吞吐
（模型 launch-bound，256→1024 实测 GPU util 36%→76%），但会改变训练动力学，需按 linear scaling
rule 调整 lr，与既有结果不可比。

其他研究工具：`neighborhood_validation.py`（2025 参数邻域）、`neighborhood_stability.py`（剔除最佳月稳定性）。
其证据索引与工作树退役记录如下。

**费用口径（2026-11-05 起）**：`walkforward_eval.py` / `neighborhood_validation.py` /
`staged_policy_sweep.py` / `vol_target_sweep.py` 默认只固定券商佣金假设（买卖万2、最低 5 元），
印花税与过户费由 `backtest.cnn_adapter.historical_costs.build_cost_resolver` 按**每笔成交的执行日**
逐笔解析（印花税 2023-08-28 前 0.001、之后 0.0005；过户费 2022-04-29 前 0.00002、之后 0.00001）。
`--fee-mode static`（或 `fee_mode="static"`）保留固定最新费率，**仅用于复现 2026-11-05 之前的旧对照**，
不得用于新验收——它会把 2021–2023 折的印花税少计一半、过户费少计一半。

## 实验复现脚本索引（2026-11-08 归档，受版本控制）

从 `tmp/`（gitignore，不入库）迁入，使 `docs/research/` 各报告的复现命令可用。
调用方式统一为 `uv run --project . python -m scripts.research.<name>`。
所有脚本以 `Path(__file__).resolve().parents[2]` 定位仓库根，产物写 `logs/`。

**输入条件**：脚本读取训练 parquet、`Z:/dev/kline/day` 原始行情、
`Z:/dev/quant_data_dev.db` 状态库与 `logs/` 下既有预测/回测产物。
除 `logs/` 与 `tmp/` 外均不在版本库；**复现需这些外部数据就位**。

### 依赖中枢

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `perm6_run.py` | 固定置换引擎执行层（`run_one`） | 无本地依赖 |
| `egroup8_run.py` | E 组执行链中枢（数据加载/指标提取/`_run_with_adapter`） | → `perm6_run` |

### 正式置换批次

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `perm_restricted.py` | 全局置换构造函数与校验（`build` / `validate`） | 无 |
| `perm_formal.py` | 正式 80 条置换批次驱动 | → `perm6_run.run_one`、`perm_restricted.build/validate` |

### E 组

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `egroup8_run.py` | `pre_filter` 预算分母辅助链 | → `perm6_run` |
| `egroup8_actual.py` | **E 主 actual 口径**八折 | → `egroup8_run`、`perm6_run` |
| `egroup8_continuous.py` | **E 连续账户** | → `egroup8_run` |
| `egroup8_summary.py` | E 组汇总（matrix / summary） | 只读 `logs/` |

### 建仓预算与面值退市过滤

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `entry_budget_run.py` | `fixed_nav` 八折单因素 | → `egroup8_run` |
| `parvalue_v2.py` | PV 四口径八折 | → `egroup8_run` |
| `parvalue_summary.py` | PV 八折汇总 | 只读 `logs/` |
| `parvalue_continuous.py` | PV 连续账户四组 | → `egroup8_run`、`parvalue_v2` |
| `build_close_cache.py` | 构建 PV 所需原始收盘价缓存 | 读 `Z:/dev/kline/day` |

### 诊断

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `weight_drift_d0.py` | D0 单账户权重漂移/集中度/静态调仓（只读） | 读 `logs/daily_exposure` |
| `grid_stability.py` | 18 点 × 8 折参数网格统计（只读） | 读 `logs/*/backtest.json` |
| `seed_compare.py` | 训练阶段 seed 对比（只读） | 读 `run_identity.json`/`epoch_metrics.json` |

> **网格的真实结构**：`walkforward_eval.py:106-107` 定义
> `TARGET_SIZE_GRID=(60,80,100,120,150,200)`、`SELL_BUFFER_GRID=(0,200,500)`。
> 由于卖出条件只有 `rank > target_size + sell_buffer`，18 个点实际是
> **同一策略的 18 个退出阈值**（60~700，全部互异），不是 18 个独立策略。
> 已测区间 60~700；700 以上、60 以下均**未测**。详见
> `docs/research/FINAL_STATUS_20261108.md` §2.1。

**未归档的复现层级**：以下 `tmp/` 脚本未迁入，对应报告的复现**不能完整重跑**：
一次性诊断类（`bridge_*`、`f8_*`、`targetsize_*`、`f56_*`、`head_diag_*`、`pnl_*`）、
`tmp/c/` 账户审计、`tmp/audit_leakage/` 因果审计探针、
以及 3 份旧报告（`seed_robustness_20261104`、`stability_and_loss_20261104`、
`walkforward_t1_20261104`）引用的脚本**已明确遗失**，其报告内已加死链说明。

## 2026-10-30 工作树退役后的资产状态

2026-10-30 工作树退役时，一部分研究源码确未入库、随树删除；其中 18 个文件已事后从会话数据库 `opencode.db` 快照恢复并随提交 `8cd25a9` 入库。本节区分「已恢复但还跑不通」与「仅只读证据」，不把「源码可查」写成「工具链可用」。外部材料路径均相对 `C:/Users/yanwen/AppData/Local/Temp/opencode/`；这些目录只是只读证据（报告、日志、清单），不等于可运行代码，也不等于当前源码身份。

2026-10-30 三棵 CNN 研究工作树已删除，worktree 与 `research/*` 分支一并删除，未生成也未保留任何 ZIP 归档：

- `corporate-action-fix-20261027`
- `w1-fractional-scenarios-20261028`
- `validation-2025-restricted-20261029`

主区现在只有 `D:/code/cnn_full_20260905/cnn`，分支仅 `main` 与 `feature/rolling-normalization-cnn`；退役当时 HEAD 为 `997bc71`，其后有恢复与收口提交，当前值以 `git log --oneline -1` 为准。资产分四类：

- 可复用：已随合并提交进入主区、可直接按主区路径引用并可运行的模块（见「主区已提交模块」）。
- 已恢复但接口未齐：源码已由 `8cd25a9` 入库、可查阅可演进，但缺 W1 版依赖导致按当前 HEAD 跑不通（见「已恢复的 W1 / 2025 研究源码」）。
- 确实无法回收：8 个 W1 版依赖模块，`git log --all` 0 命中，`raw_patches/` 621 补丁不含（见同节末）。
- 仅只读证据：外置审查/交付目录中的报告与日志仍在，是时间点冻结结论，与已入库源码互为交叉校验。

## 已恢复的 W1 / 2025 研究源码（可查阅，但当前跑不通）

恢复代理以只读方式访问 `C:\Users\yanwen\.local\share\opencode\opencode.db`，以 `read` 文件快照为字节级基线、重放其后变更事件，重建全部 18 个目标文件，提交 `8cd25a9`（6382 行新增），逐字节比对 MANIFEST 为 18/18 一致；`ff7e606` 再为 `run_2025_restricted.py` 加 `# noqa: I001` 守 CI 零告警。证据目录 `recovered_w1_20261030/`（`MANIFEST.json`/`REPORT.md`/`raw_patches/`/`recovered/`）。

已入库、可按主区路径查阅的源码：

- `backtest/cnn_adapter/fractional_scenarios.py`
- `backtest/cnn_adapter/fractional_prefix_gate.py`
- `backtest/cnn_adapter/fractional_scenario_cli.py`
- `backtest/cnn_adapter/prefix_attestor.py`
- `backtest/cnn_adapter/prefix_ledger_verifier.py`
- `backtest/cnn_adapter/validation_2025_bridge.py`
- `backtest/cnn_adapter/validation_2025_execution.py`
- `scripts/run_2025_ab_execution.py`
- `scripts/run_2025_restricted.py`

对应测试同样已入库：`test_fractional_scenarios.py`、`test_prefix_attestor.py`、`test_prefix_ledger_verifier.py`、
`test_validation_2025_bridge.py`、`test_validation_2025_execution.py`、`test_2025_restricted.py`、
`test_2025_restricted_fix2.py`、`test_2025_restricted_fix3.py`、`test_ca_evidence_adapter.py`。

**恢复 ≠ 可用。** 恢复出的是 2026-10-29 08:00 会话被中止时的真实未完成状态。按主区当前 HEAD 实测：`test_fractional_scenarios` 为 OK(skipped=7)——7 个用例依赖 W1 版 `staged_candidate_runner`/`staged_production_inputs` 接口（`fractional_scenario` 参数、prefix proof 前置门禁、`--prefix-stop-after-close`/`--information-cutoff` CLI），被显式 `@unittest.skip`，属**跳过而非通过**；`test_prefix_attestor` 1 error、`test_prefix_ledger_verifier` 1 error（pin 陈旧，删除前冻结于 07:00、被 pin 文件 07:58 被改；两个 pin 世代互相矛盾）；`test_2025_restricted*` 与 `test_ca_evidence_adapter` 全部报错，形态是运行期 `FileNotFoundError`（按绝对路径读已退役树或只在 `Temp/opencode` 下的契约文件；具体缺失项随工作区改动而变，以实时运行输出为准）。`test_validation_2025_bridge`(17)/`test_validation_2025_execution`(4) 全绿。

**确实无法回收的 8 个 W1 版依赖模块**（缺它们就无法跑 W1 条件模拟）：`staged_candidate_runner`、`staged_production_inputs`、`corporate_action_context`、`historical_costs`、`staged_order_strategy`、`raw_market_provider`、`raw_market_inputs`、`corporate_action_snapshot_loader`。区分要点：主区现有同名模块**已入库可复用**，但 W1 树上的**那版接口**在 `git log --all` 0 命中、`raw_patches/` 621 补丁中无记录。不得把主区版本套上 W1 名号后声称 W1 工具链已恢复。这些脚本仍全部不属于生产默认 backtest 入口。

## 主区已提交模块（可复用）

以下 6 个生产候选模块已合并入主区 `backtest/cnn_adapter/`，可直接按主区路径引用；对应 6 个测试同步在 `tests/unit/backtest/`：

- 原始行情通用层：`raw_market_inputs.py`、`raw_market_provider.py`。
- CA 上下文：`corporate_action_context.py`、`corporate_action_snapshot_loader.py`。
- 单窗候选 core 运行器：`staged_candidate_runner.py`。
- 冻结输入准备/编排：`staged_production_inputs.py`。

入口与证据：

- 输入准备入口：`python -m backtest.cnn_adapter.staged_production_inputs --prepare-only ...`；需完整的显式输入配置，并写入新的输出目录。
- 单窗运行入口：`python -m backtest.cnn_adapter.staged_candidate_runner ...`；属候选 API/CLI，门禁显式标注为未闭合，不能当作默认策略结论。
- 模块证据：`corporate_action_context_independent_qa_20261027/reverify1/REPORT.md`、`staged_runner_independent_qa_20261027/reverify1/REVERIFY_REPORT.md`、`staged_integration_independent_qa_20261028/reverify1/QA_REPORT.md`。机械 PASS 有边界；来源血缘与真实业绩仍未签收。

## 仅只读证据（时间点冻结结论）

下列报告记录的是当时行为与审查结论，本身不是源码，也不能据此重跑；对应源码已由 `8cd25a9` 恢复到主区，但与报告所述状态并不等价，不能互相替代：

- 2025 边界：`validation_2025_bridge_independent_qa_20261029/REPORT.md`（身份 FAIL）、`validation_2025_bridge_fix1_20261029/REPORT.md`（fix 记录与 199 项定向测试，无独立最终身份验收）、`validation_2025_bridge_delivery_20261029/REPORT.md`、`validation_2025_data_preflight_20261029/REPORT.md`、`validation_2025_ca_two_event_audit_20261029/REPORT.md`、`validation_2025_ca_evidence_adapter_20261029/REPORT.md`、`validation_2025_ab_v2_abort_audit_20261029/REPORT.md`。均无年度 A/B NAV，须继续保留 `IDENTITY_LOCAL`、`PIT_UNPROVEN`、`INCOMPLETE` 与 `actual_after_tax_target_eligible=false`。
- W1 fractional：QA `w1_fractional_scenarios_independent_qa_20261028/`、交付 `w1_fractional_scenarios_delivery_20261028/EXECUTION_REPORT.md`。floor/ceil 结果与覆盖不完整，官方配售/PIT 证明缺失。
- W1 prefix/attestor：`w1_prefix_fix5_20261028/`、`w1_dual_core_identity_fix3_20261029/`、`w1_prefix_independent_qa_20261028/`、`w1_dual_core_identity_independent_qa_20261029/`。可信 pin 仍未设定，真实多路径证明与业绩 BLOCKED。
- W1 真实前缀/ceil：`w1_real_prefix_exploration_20261029/REPORT.md`、`w1_real_prefix_independent_audit_20261029/REPORT.md`、`w1_ceil_precision_independent_qa_20261029/REPORT.md`。记录为 INCOMPLETE，无生产证明。

## 冻结的无关研究报告（主区路径）

以下内容原位于 `corporate-action-fix-20261027` 树内，该树删除后一律改用主区或外置证据路径，不再引用原 worktree 路径：

- 历史基线：主区快照 `research/goal/REPORT.md`（READ ONLY，ruff 已 exclude）与 `research/goal_repro/REPORT.md`（2026-09-28 复现）；两者都不是 CA/W1/2025 验收材料。
- 整合状态与 CA 范围：`docs/research/20261026/ENGINEERING_STATUS.md`、`corporate_action_tax_tdd_plan.md`、`staged_order_strategy_delivery.md`。
- 合并决策、排除文件与源码状态：[`docs/research/worktree_consolidation_20261030/README.md`](../../docs/research/worktree_consolidation_20261030/README.md)。该文档已随 `79cc2b7` 合并入主区；源树已删除且未归档，但其研究源码已事后恢复入库（`8cd25a9`）。
