# 研究脚本与证据索引

## 按任务选择入口

| 任务 | 从哪里开始 |
|---|---|
| 只查 v2 日期 | `uv run --project . python -m scripts.research.walkforward_folds_v2 --protocol half_year`。仅打印折表，无需行情文件。 |
| 预检半年训练 | `uv run --project . python -m scripts.research.walkforward_train --fold F1 --fold-set v2 --train_protocol half_year --dry-run`。读取指定或默认 Parquet 估算窗口，不训练。 |
| 回放半年固定主档 | 用[完整日历预测](#半年固定主档回放)跑 `walkforward_eval --backtest --target-only`。完整历史网格和预注册判据另见[半年报告](../../docs/research/walkforward_v2_halfyear_results_20261112.md)。 |
| 检查分批退化 | 用[半年单折退化门](#half_year-单折退化门默认f1)的默认 dry-run 核对输入身份，需要预测和市场文件。 |
| 查学习型仓位验证 | [v2 F3 流程](../../docs/research/NEXT_EXPERIMENT_PLAN.md#v2-f3-已完成到哪里)记录三臂及未完成项。[税后入口](portfolio_f3_validation.py)尚未运行正式账户。 |
| 复现 PIT 面板与回测 | `.\.venv\Scripts\python.exe -m scripts.research.walkforward_b4060_pit --stage backtest --folds OOD_1M --preds-dir logs/exp_blend_20261226/preds --out-root logs/b4060_p10_smoke --workers 1`。覆盖 `pit` / `train` / `backtest` / `all`；说明见[5,215 股报告](../../docs/research/walkforward_b4060_pit_5215_20261226.md)。 |
| 超参校验与外生源择时 | 超参/排序校验见 `hparam_validate_b4060.py`（[报告](../../docs/research/hparam_validation_b4060_20261226.md)）；仓位控制与外生风格/两融/国债/行业/大宗评估见 `eval_cash_policy_b4060.py` / `eval_cash_policy_tier2e.py`（[报告](../../docs/research/cash_policy_evaluation_b4060_20261226.md)）。 |
| **`B4060_robust_v2` 主基线封包** | `train_final_b4060_robust_v2.py`（28 模型 `6.86 MB`：20 选股树 + 5 `xgb_d2_def_es` + 3 `C_attn_lam050` + SHA-256 校验与 `2026-12-18` 自检）；总表见 [主基线与权重总表](../../docs/research/b4060_robust_v2_baseline_20261227.md)。 |
| 控仓深模型 / 联合排序 / 双雷达融合 | GPU 深树与时序网络见 `eval_cash_deep_gpu.py`（[报告](../../docs/research/cash_deep_gpu_20261227.md)）；现金 `[CASH]` 联合排序见 `eval_cash_joint_rank.py`（[报告](../../docs/research/cash_joint_rank_20261227.md)）；无前视双雷达谨慎法融合见 `eval_dual_radar_fusion.py`（[报告](../../docs/research/dual_radar_fusion_20261227.md)）。 |

### 半年固定主档回放

历史结果复现须匹配原代码、core 版本、冻结 `config.json`、checkpoint、Parquet 和执行市场输入。历史半年主档训练实跑为 seed 42、batch 1024、workers 2、lr `1.2e-3`、每股窗口上限 250。以下是 v2 F1（测试窗 2020-10 至 2021-03）的单折入口，使用独立输出目录。用当前环境回放时按当前版本报告结果。

```bash
uv run --project . python -m scripts.research.walkforward_fullcalendar --fold-set v2 --train_protocol half_year --folds F1 --old-root logs/walkforward_v2_halfyear --run-dir run_s42 --out-root logs/repro_v2_halfyear_preds
uv run --project . python -m scripts.research.walkforward_eval --fold-set v2 --train_protocol half_year --fold F1 --preds logs/repro_v2_halfyear_preds/F1/preds.npz --backtest --target-only --out-root logs/repro_v2_halfyear_target
```

已有对应完整日历预测可直接作为 `--preds`，市场路径见回测 `--help`。`--target-only` 只回放固定 `target(100,500)`，不产出完整网格或预注册汇总。历史复现仍受财务前视与税前口径限制。

## half_year 多 seed 准备

`halfyear_seed_study` 的 `plan` 生成计划，`ensemble` 将三份既有预测等权汇总。两者均不启动训练、推理或账户。现有回测入口拒绝 `kind=seed_ensemble`，生成预测后仍不能用该入口回测集成策略。

输入是研究清单或三父预测清单。输出在 `tmp/halfyear_seed_study/<generation>/`，使用新名称，只读取含 `COMPLETE.json` 的完整产物。

```powershell
python -m scripts.research.halfyear_seed_study plan --snapshot <40位H> --input-manifest tmp/input.json --generation study1
python -m scripts.research.halfyear_seed_study ensemble --parents-manifest tmp/parents.json --generation ensemble-f1
```

<details>
<summary>清单字段与产物身份</summary>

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
不提供单 checkpoint 字段。

</details>

`walkforward_eval --backtest --target-only` 仅调用 target100/sell500 一次，
默认关闭；输出 `evaluation_scope=target_primary_only` 和缺失覆盖列表。
它保留现有协议/税守卫，summary/preflight 拒绝按全网格解释这类产物。
研究任务未运行；科学协议与待执行门见
[Agent Note](../../docs/agent/note/proposed/process/2026-11-13-halfyear-seed-study.md)。

## half_year 单折退化门（默认F1）

`halfyear_gate1_run.py` 在 `v2/half_year` 中比较固定策略 A 与退化分批 A_deg（band10）。默认 F1 的测试窗为 2020-10 至 2021-03。
既有 G-A 的1折PASS只覆盖F1；结果与范围见[单折报告](../../docs/research/halfyear_gate1_f1_20261113.md)，
角色定义见[开发协议](../../docs/agent/note/proposed/feature/2026-11-13-batched-four-arm-dev-protocol.md)和[实现身份](../../docs/agent/note/proposed/feature/2026-11-13-batched-implementation-identity.md)。

### 先做 dry-run

退化门的真实运行比较两种策略的净值、成交和意图。默认 dry-run 只校验输入的结构、路径与字节身份。准备完整日历预测及其配套身份文件、用于解析训练产物的源码根、原价行情目录、状态库和指数目录。非 F1 还需该折的 `--study-plan`。将下面的路径替换为本机可读位置；Windows 的状态库使用绝对盘符路径，Linux 使用本地绝对路径。

Windows PowerShell（`halfyear_gate1_launch.ps1`）：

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

Windows 与 Linux 通用（Python launcher，无需 PowerShell）：

```bash
generation="f1_gate1_dry_$(date -u +%Y%m%d_%H%M%S)_$(python -c 'import uuid; print(uuid.uuid4().hex[:8])')"
uv run --project . python -m scripts.research.halfyear_gate1_launch \
  --preds /path/to/preds.npz --source-repo /path/to/source_repo --generation "$generation" \
  --raw-market-dir /path/to/kline/day --status-db /path/to/quant_data_dev.db \
  --index-dir /path/to/kline_index/day --python-exe .venv/bin/python
```

结果见 `tmp/halfyear_gate1/<generation>/verdict.json`。`DRY_RUN_VALIDATED` 表示预检通过，退化一致性须由账户运行验证。错误详情也写入该文件。

<details>
<summary>真实账户执行的条件与台账</summary>

真实执行须显式传 `--execute`（PowerShell 为 `-Execute`），使用干净的执行树和全新 generation。`SourceRepo` 是 checkpoint 与训练身份的只读解析根，独立于执行树的干净检查。已有本地 `.venv` 时 launcher 优先使用它（Windows 为 `.venv/Scripts/python.exe`，Linux 为 `.venv/bin/python`），须确认与预期环境一致。
执行固定 CPU/frozen-NPZ/model-inference=false；GPU 查询仅诊断，不写 idle。
原有三次有效内存采样最小值至少 4 GiB、可读进程信息且无竞争入口、输入身份与锁等门仍有效，无 skip 开关。

内容锁在 Windows 上以 `GENERIC_READ / FILE_SHARE_READ` 只读句柄拒绝并发写与替换；在 POSIX 上以 `flock(LOCK_SH)` 共享锁拒绝协作写者，并在消费前后以内容摘要复核非协作写者造成的漂移。
StatusDb 在 Windows 传有效绝对 drive locator（如 Z:），不自行换成 UNC 或带 URI 元字符的路径；Linux 传本地绝对路径。
consumer access 与 canonical 身份分开；输入 manifest/锁保留物理身份，消费和漂移检查验证映射未变。
真实长任务经 tmux 后台、显式进入执行 tree 并保留退出 pane；stdout/stderr 与 launcher 台账位于
`<tree>/tmp/halfyear_gate1_launch/<generation>`，账户及比较证据位于 `<tree>/tmp/halfyear_gate1/<generation>`。
真实 child 退出码只读取 launcher 持有进程对象写出的 `launcher.json`；pane 状态不能替代它。

</details>

## 滚动验证（walkforward）工具链

`four_arm_run.py` / `four_arm_launch.ps1` 比较 v2 `half_year` 分批策略，默认 F1、dry-run。该实验的 A/B/C/D 分别为固定策略、只分买、只分卖、双侧分批。
F1沿用原引用检查，显式execute后按A→B→C→D串行；新树的代码漂移不会自动继承旧F1证据。
F2–F10须提供 `--study-plan`、本折 `--gate1-reference` 及 `--gate1-manifest-sha256`。
默认只读复用本折G-A的完整A，运行B→C→D；显式 `--replay-a` 必须与54次账户计划一致。
不支持band100或任意输出根；产物分别位于 `tmp/four_arm/<generation>` 与 `tmp/four_arm_launch/<generation>`。
冻结范围、五项政策计数及费用/场景覆盖定义见[band10 执行 note](../../docs/agent/note/implemented/feature/2026-11-13-four-arm-band10-run.md)。
固定F1真实四臂已完成，结果见[完整报告](../../docs/research/halfyear_four_arm_f1_band10_20261114.md)；采集完整不等于收入验收，D本折超额为负，G-C未观察场景仍未验证。

`four_arm_study.py plan --input <descriptor.json> --generation <new>` 只生成固定计划，
`summary --input <index.json> --generation <new>` 只读40格证据；均不启动账户，产物仅 `tmp/four_arm_study/<new>`。

<details>
<summary>四臂计划与汇总的输入字段</summary>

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

</details>

### 折集与通用脚本

> **协议偏离（必读）**：预注册 §2（`walkforward_prereg_20261101.md:20-22`）规定的是
> `expanding window`（`train` 自 2013-01-01 起膨胀）。D0 实际执行的是
> `--train_protocol half_year`（每折训练窗 = `train_end` 前 6 个完整日历月），
> 授权来自 `docs/research/NEXT_EXPERIMENT_PLAN.md` §8.1，说明见
> `docs/research/d0_halfyear_20261106.md`。因此「预注册 expanding + 当前 D0 数据」
> **从未执行**；现存 expanding 产物在 `logs/walkforward/`，用的是旧 parquet
> `...26c3db036a26`（含前视），**不可与当前 D0 对比**。
> `walkforward_folds.py` / `walkforward_train.py` 的 `--train_protocol` 默认值仍是
> `expanding`。复现 2026-11-06 的 D0 半年结果才需显式传 `--fold-set d0 --train_protocol half_year`。

**默认数据文件**由 `config/defaults.py` 的 `DEFAULT_PARQUET` 指定。Windows 路径为
`Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`
（12,404,539 行 × 70 列）。该文件仍存在已确认的财务公告日前视，正式验收需使用重建数据。[数据重建与验收范围](../../docs/research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)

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
| `early_stop_metric_diagnosis.py` | 只读既有产物，测 val 期指标与 test 年化的 Spearman（n=8 精确置换 + Bonferroni）；给出 best-epoch 与 epoch 级两种口径、替代指标（`t1/t10/t100/head_rev/十分位单调性`）与留一稳健性 | 终端表（无落盘） |
| `f1_execution_attribution.py` | 历史 D0 F1（对应 v2 F3 的测试窗）执行归因。A 为原价、历史费率、期末估值，B 改固定费率，C 用复权价、固定费率与强制清算。[报告](../../docs/research/f1_execution_attribution_20261106.md) | `tmp/f1attr/attribution.json` |
| `v2_pipeline.py` | v2 协议全流程编排（预注册 `docs/research/walkforward_prereg_v2_20261109.md`）：`select-cap`（按 §4.4 只读 val 与算力成本选 cap，禁止读 test 窗）→ `train`（逐折串行）→ `infer`（完整日历）→ `backtest`（主口径 / `--with-st-filter` 独立目录）→ `continuous` → `neighborhood`（§6.1 阈值邻域）→ `summary`（#1–#10）；每阶段幂等，`status` 只读进度，`all` 在 cap 未定选时直接退出 | `logs/v2_cap_selection.json`、`logs/walkforward_v2*` |
| `run_fingerprint.py` | 源码及环境指纹快照（`FINGERPRINT_VERSION="v1"`）。`SOURCE_FILES` 由训练和评估两组清单组成，当前分别为 23 和 6 个文件。`write_fingerprint` 记录逐文件 SHA-256、Git 状态及 Python、依赖、GPU 信息，`verify_fingerprint` 对快照已有条目重算比对。 | `<out_dir>/source_fingerprint.json` |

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

`walkforward_continuous.py` 支持 `--fold-set {d0,v2}`，直接运行默认取 D0。`v2_pipeline continuous` 显式选择 v2，并核验十折及其声明窗覆盖。v2 编排的 `backtest` 与 `neighborhood` 共用逐折输入与产物身份校验，两者使用各自的参数与输出目录。[编排实现](v2_pipeline.py) · [连续账户入口](walkforward_continuous.py)

## 历史 D0 完整日历复现

**两套推理路径必须区分**，否则会重现「少 11 个交易日」的截尾错误：

| 路径 | 脚本 | 覆盖 | 用途 |
|---|---|---|---|
| **完整日历（D0 标准）** | `walkforward_fullcalendar.py` | 声明窗全交易日（F1 119 日、F5 118 日…） | **验收/判据/连续账户** |
| 标签耦合（历史路径） | `walkforward_eval.py` 默认推理 | 仅 `require_labels=True` 可覆盖日（F1 108 日） | 仅供对照，**不可与冻结 D0 比** |

训练的 `--all` 串行运行 F1–F10。D0 验收只用 F1–F8，F9/F10 用于诊断。

```bash
# 1) D0 半年训练示例。历史结果复现按冻结 config.json；这里使用吞吐配置。
uv run --project . python -m scripts.research.walkforward_train \
    --fold F1 --seed 42 --train_protocol half_year \
    --batch_size 1024 --num_workers 4 --lr 1.2e-3 \
    --out-root logs/walkforward_d0
uv run --project . python -m scripts.research.walkforward_train \
    --all --seed 42 --train_protocol half_year \
    --batch_size 1024 --num_workers 4 --lr 1.2e-3 \
    --out-root logs/walkforward_d0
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

**费用口径（2026-11-05 起）**：`walkforward_eval.py` 和 `neighborhood_validation.py`
默认只固定券商佣金假设（买卖万2、最低 5 元），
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

### 诊断

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `weight_drift_d0.py` | D0 单账户权重漂移/集中度/静态调仓（只读） | 读 `logs/daily_exposure` |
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

## W1 与 2025 历史研究资产

W1 和 2025 的 18 个源码及测试文件见 `8cd25a9`。W1 专用接口缺少八个历史版本依赖，前缀测试仍有已知身份校验错误；2025 受限回放缺全年 A/B 净值。

## 主区已提交模块（可复用）

以下 6 个生产候选模块已合并入主区 `backtest/cnn_adapter/`，可直接按主区路径引用；对应 6 个测试同步在 `tests/unit/backtest/`：

- 原始行情通用层：`raw_market_inputs.py`、`raw_market_provider.py`。
- CA 上下文：`corporate_action_context.py`、`corporate_action_snapshot_loader.py`。
- 单窗候选 core 运行器：`staged_candidate_runner.py`。
- 冻结输入准备/编排：`staged_production_inputs.py`。

入口与证据：

- 输入准备入口：`python -m backtest.cnn_adapter.staged_production_inputs --prepare-only ...`；需完整的显式输入配置，并写入新的输出目录。
- 单窗运行入口：`python -m backtest.cnn_adapter.staged_candidate_runner ...`；属候选 API/CLI，门禁显式标注为未闭合，不能当作默认策略结论。

## 归档与专题子目录

| 子目录 | 文件数 | 说明 |
|---|---:|---|
| [`archive_202611_xgb_blend/`](archive_202611_xgb_blend/AGENTS.md) | 18 | 2026-11 `exp/xgb-cnn-blend` 与 F71 `past_only_v1` 独立探索脚本归档（无生产/测试引用；历史 `990e3d03e1f9` 含财务前视） |
| `causal_probe/` | 18 | 合成因果边界探针工具包 |
| `commoninit_capacity_profile/` | 19 | 共同初始化容量与性能剖析工具包 |
