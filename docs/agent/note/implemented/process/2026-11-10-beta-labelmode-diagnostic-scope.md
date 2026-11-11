# Agent Note: 低 beta 假设诊断实验（label_mode excess→absolute）的范围与隔离

Status: implemented — 诊断约束已落地（worktree `feat/beta-diag`，产物 `logs/beta_diag/`）

## Problem

v2 十折协议的判据 #4（联合 ≥8/10）实测 6/10，失败折 F3/F6（收益为负）、F8/F10（超额为负）。
已有一个候选解释：训练标签用截面超额（`LABEL_MODE=excess`）可能让模型放弃市场方向，
而 long-only top-10 组合仍带市场暴露，因此在牛市折跑输。

这需要一次实验来检验「把标签改成绝对收益会不会改善高市场收益折的超额」，但**不能**污染
已冻结的 v2 十折结论，也**不能**把事后挑的折包装成干净 OOS。本 note 记录这次诊断实验为什么
这样划定范围、为什么必须先复现 excess 基线、以及如何与 v2 主协议隔离。

## Decision

### 1. 只选 F3/F8/F10 三折（不是全部十折）

- 折选择来自**看过 v2 结果之后**的失败清单：F3（唯一负收益折）、F8（牛市跑输 1）、
  F10（牛市跑输最严重）。这是**开发期/事后选折诊断**，不是 OOS。
- 三折覆盖「负收益」与「两个牛市跑输」两类失败，信息量最大；重训十折的算力（≈13h 已控制在
  三折上界内）与实际收益不成比例。
- **代价（写死并接受）**：F3 是唯一低市场收益折对照，对照样本 n=1，不构成任何统计显著性依据。
  因此判定改用**事前经济容忍阈值** `Δexcess_F3 ≥ −3.0pp` 的三分类（支持/不一致/不确定），
  且唯一充要条件要求 **F8 与 F10 都改善且都转正**（任一处 `Δexcess ≤ 0` 或未转正即判不一致），
  措辞层面禁止「显著/不显著」。
- 明确禁止把三折 absolute 结果与其余七折旧 excess 结果拼成「十折 / x10 / 8/10」。
  理由：跨变体拼接会制造一个既非 A 也非 B 的指标，且分母（折数）语义被破坏。
- H0/H1 判定只对三折可观测终点成立，不外推十折或未来窗口。

### 2. 必须先跑 excess 基线复现（变体 A），且以 F10 为门

- 变体 A（`label_mode=excess`）+ 变体 B（`label_mode=absolute`）除标签外全部相同；
  若不对照 A，就无法区分「标签的效应」与「环境/代码漂移的效应」。
- 先只跑 F10（跑输最严重）作为**门**：若 A 不能复现
  `logs/walkforward_v2_core013_fullcalendar_bt/F10/backtest.json`（判据：`annualized_return` 与
  `excess` 两个字段与 v2 参考**逐位相等或仅差 1 ULP**），立即停止，不跑 B。
  `best_epoch` 不同但两指标逐位相同时允许继续，但必须记录差异与实际 `epochs_run`。
  **不得**用 0.10pp 之类业务容差作为「是否复现」的标准（0.10pp 量级只允许出现在结果分类的
  经济差异讨论中）。
- 复现门的作用是把「配置漂移」与「标签处理效应」分开；先跑 F10 是因为它 `best_epoch=1`、
  `epochs_run=6`，单折成本最低且失败最严重，是性价比最高的门。
- A 的复现同时是「`--label_mode` 最小改动没有改变 excess 路径行为」的最强证据。

### 3. 与 v2 主协议的隔离（口径不混）

- **只读** v2 主产物：`logs/walkforward_v2*`、`logs/walkforward_d0*`、`logs/KEEP` 一律不写；
  不重算 v2 的 `summary.json` / `verdict.json`。
- 全部产物落 `logs/beta_diag/{A,B}_{train,infer,bt}/`，与 v2 目录并列不重叠。
- 不修改 `docs/research/walkforward_prereg_v2_20261109.md`（冻结）；本实验另立独立预注册
  `docs/research/beta_labelmode_diag_prereg_20261110.md`。
- v2 正式判据 `#4=6/10, passed=false` 保持不变；本实验不改变、不更新、不覆盖该结论。
- `label_mode` 贯通只在 worktree `feat/beta-diag` 的 `scripts/research/walkforward_train.py`
  做 3 处最小改动（CLI 参数、`build_fold_args` 关键字参数、`train_fold` 透传），
  默认值 `excess` 保持 v2 生产口径逐位不变；不触碰 `scripts/research/v2_pipeline.py`
  的默认输出路径常量。

### 4. 机制结论的边界

三折收益/超额变化只支持**处理效应**。要写「beta 中介」，必须另给中介证据（组合收益对市场
收益的 beta 或暴露的前后变化，含口径与局限）。无中介证据时只能写「处理组收益/超额变化」，
不得写「证明了 beta 是根因」「实现市场中性」。

## Alternatives considered

1. **重训全部十折**：否决。成本约 13h×3 以上，且核心问题（两个牛市折是否改善）在三折上即可
   回答；十折还会诱导出被禁止的「新版 8/10」汇总。且事后选折的性质无法靠补全折数变成 OOS。
2. **跳过 excess 基线复现，直接跑 absolute**：否决。没有 A 就没有对照组，「absolute 结果与 v2
   不同」既可能是标签效应，也可能是环境/代码漂移（torch/cuDNN/workers/数据版本）。先跑 F10 门
   是最便宜的排除法。
3. **在 `v2_pipeline.py` 增加 `--label-mode` 分支并复用其编排**：部分采纳又否决。`v2_pipeline`
   的默认根（`DEFAULT_TRAIN_ROOT` 等）与「重算 summary/verdict」逻辑直接指向 v2 主产物，
   复用编排会把本实验拖进 v2 口径。改为直接调用底层 `walkforward_train` /
   `walkforward_fullcalendar` / `walkforward_eval` 三个脚本，产物根全部显式指定。
4. **用十折 n=10 样本内回归 beta=+0.275 当作机制证据**：否决。该统计本身是样本内、单变量描述，
   且剔 F1 后是 n=9（不是 n=10）；作为机制证据属于循环论证。
5. **把 `label_mode` 做成通用配置项并加到 `train.py` 默认链**：否决（本轮）。`train.py` 已有
   `--label_mode`，但 `walkforward_train` 为满足 v2 预注册把标签写死 `excess`；本轮只加一个
   默认 `excess` 的透传旋钮，风险面最小，避免影响其他走 `train.py` 的链路。

## Consequences

- **实测结论：与 H1 不一致（H1 不成立）。** `Δexcess` 为 F3 −3.32pp、F8 −43.12pp、F10 +30.53pp；
  F8/F10 的 `excess_absolute` 分别为 −53.55%/−0.54%，**均未转正**；F3 超出 −3.0pp 容忍阈值。
  三折联合通过 A=0/3、B=0/3（描述性，n=3，禁止与其余七折合并）。
- 基线复现全部通过：F3/F8/F10 的 `annualized_return`/`excess` 与 v2 **0 ULP**，
  逐 epoch `train_loss`/`val_loss`/`val_rank_ic` 全 0 ULP（13/13、13/13、6/6），
  `preds.npz` SHA256 与 v2 相同。
- 机制**未验证**：`backtest.json` 不含逐日 NAV，无法估计 beta 中介；F10 改善、F8 恶化方向相反，
  本身也不支持「统一学到市场方向」的叙事。因此只写处理效应，不写「beta 是根因」「市场中性」。
- 结论仅在 F3/F8/F10 三折、seed=42、cap=None、bs1024/workers2 下成立；不外推。
- F3 对照 n=1，分类是描述性分组而非显著性检验；`X=3.0pp` 是事前经济约定。
- 复现门未过时整个实验判「无效（不复现）」，不产出 H1 判定。
- `walkforward_train.py` 新增 `--label_mode {excess,absolute}`（默认 `excess`）与
  `build_fold_args(..., label_mode=...)`；`excess` 路径行为由默认值单测 + A 变体复现双重保证。
- 产物在 `logs/beta_diag/`（gitignored），运行台账 `tmp/beta_diag_ledger.tsv`、
  逐 epoch 对比 `tmp/epoch_ulp_compare.ps1`（原始路径为 `tmp/<file>`，worktree 已清理，
  归档副本见 `D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\beta_diag_ledger.tsv`
  与 `D:\code\cnn_evidence\beta_diag_20261111\worktree\tmp\epoch_ulp_compare.ps1`），结果报告
  `docs/research/beta_labelmode_diag_results_20261111.md`。
- worktree 退役后，上述 gitignored 产物与脚本已归档到 `D:\code\cnn_evidence\beta_diag_20261111\worktree\`
  （逐文件 SHA256 与路径映射见该归档根 `MANIFEST.md`），这是这些证据的当前唯一位置。
- rolling 网格与 target 方向不一致（F3/F10 的 B rolling 仍为负），结论对策略族敏感；
  但预注册只以 `primary.target` 判定，改用 rolling 属于新实验。
- v2 主协议与其冻结产物未被触碰；本 note 不构成对 v2 判据的修订。
