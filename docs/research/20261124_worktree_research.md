# 2026-11-24 worktree 研究交付

## 汇总

本轮登记了 30 个 worktree：主树 `cnn` 与 29 个 detached worktree；全部 HEAD 为 `b404701b2cdb1872fe3c530655e4b6d89e410a4b`，非主树没有独有提交、tracked 修改或未跟踪 Git 文件。

29 个研究树合计 15,227 个文件、约 15.1 GB。主树 `tmp/worktree_research_20261124/` 现存放筛选后的有效产物：**4,233 个文件、约 0.72 GB，全部以同盘硬链接落地**，覆盖每棵树的报告（271 份 .md）、协议、脚本、时间线日志（523 份）、清单和小于 10 MB 的结果表（含 CSV/JSON/JSONL/GZ/图片）。可再生的二进制中间缓存（`.npz/.npy/.parquet/.pth/.pkl`，10,970 个文件、约 10.7 GB）与 24 个 ≥10 MB 的文本结果（约 2.1 GB）未归集；29 个原 worktree 已删除，这些文件不再保留，需要时按脚本重生成。保留与跳过逐文件记录见 `tmp/worktree_research_20261124/_kept_manifest.csv` 和 `_skipped_manifest.csv`；早期全量采集清单见[历史交付清单](20261124_worktree_research_manifest.csv)，其中镜像路径为历史位置。

镜像内报告的超链接以原 worktree 相对结构为准，保留在镜像内。树内对小型 CSV/JSON 的引用可解析；指向被跳过缓存的跨目录链接已失效，需按脚本重生成。

微盘池内量价模型在历史主十折达到 8/10，平均每半年领先同池随机十股 4.76 个百分点，最近两个半年平均落后细风格匹配组合 1.13 个百分点。五日反转单独使用时在主窗领先同池随机，但在共同支持微盘池里去掉这一列重新训练，早期、主窗、近期三个阶段的平均收益均略有提高。现有结果支持继续检验池内选股，尚未确定收益来自哪项独立特征。原 CNN 加市值百分位后，主十折的微盘入选次数未增加。[池内量价模型](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/micro_skill/REPORT.md) · [反转特征删除检验](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/reversal_matrix/REPORT.md) · [原 CNN 市值输入对照](../../tmp/worktree_research_20261124/sol-broad-1124/tmp/size_rank_cnn/RESULTS.md)

## 交付导航

路径均相对仓库根目录；`tmp` 中的原始结果、脚本和数据为 ignored 证据。

| Worktree | 主题与主要报告 |
|---|---|
| `sol-blend-1124` | 组合预测：[BLEND_REPORT.md](../../tmp/worktree_research_20261124/sol-blend-1124/tmp/BLEND_REPORT.md) |
| `sol-broad-1124` | 全市场排名及 CNN 对照：[BROAD_RANK_REPORT.md](../../tmp/worktree_research_20261124/sol-broad-1124/tmp/BROAD_RANK_REPORT.md)、[paired CNN](../../tmp/worktree_research_20261124/sol-broad-1124/tmp/causal_cnn_pair/REPORT.md)、[size rank CNN](../../tmp/worktree_research_20261124/sol-broad-1124/tmp/size_rank_cnn/REPORT.md) |
| `sol-calendar-1124` | 日历与择时：[RESULTS.md](../../tmp/worktree_research_20261124/sol-calendar-1124/tmp/calendar_tom_1124/RESULTS.md) |
| `sol-calendartrack-1124` | 指数跟踪与主动换股：[REPORT.md](../../tmp/worktree_research_20261124/sol-calendartrack-1124/tmp/REPORT.md) |
| `sol-cashnotice-1124` | 现金公告与交易机会：[REPORT.md](../../tmp/worktree_research_20261124/sol-cashnotice-1124/tmp/REPORT.md) |
| `sol-causalrank-1124` | 因果排序：[REPORT.md](../../tmp/worktree_research_20261124/sol-causalrank-1124/tmp/causalrank/REPORT.md) |
| `sol-clock-1124` | 信号时钟：[CLOCK_REPORT.md](../../tmp/worktree_research_20261124/sol-clock-1124/tmp/CLOCK_REPORT.md) |
| `sol-cross-1124` | 横截面、微盘现金、同伴与反转：[cross](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/cross/REPORT.md)、[micro cash](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/micro_cash/REPORT.md)、[micro skill](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/micro_skill/REPORT.md)、[reversal matrix](../../tmp/worktree_research_20261124/sol-cross-1124/tmp/reversal_matrix/REPORT.md) |
| `sol-div-1124` | 分红：[REPORT.md](../../tmp/worktree_research_20261124/sol-div-1124/tmp/dividend_1124/REPORT.md) |
| `sol-earn-1124` | 公开财报表现：[REPORT.md](../../tmp/worktree_research_20261124/sol-earn-1124/tmp/perf_public_1124/REPORT.md) |
| `sol-exit-1124` | 退出风险：[exit_report.md](../../tmp/worktree_research_20261124/sol-exit-1124/tmp/exit_report.md) |
| `sol-floor-1124` | 价格下限：[RESULTS.md](../../tmp/worktree_research_20261124/sol-floor-1124/tmp/floor/RESULTS.md) |
| `sol-holder-1124` | 股东户数事件：[REPORT.md](../../tmp/worktree_research_20261124/sol-holder-1124/tmp/holder_event/REPORT.md) |
| `sol-independent-1124` | 独立强势对照：[RESULTS.md](../../tmp/worktree_research_20261124/sol-independent-1124/tmp/strength/RESULTS.md) |
| `sol-indexflow-1124` | 指数调入及延迟交易：[DELAY_RESULT.md](../../tmp/worktree_research_20261124/sol-indexflow-1124/tmp/DELAY_RESULT.md)、[RESULT.md](../../tmp/worktree_research_20261124/sol-indexflow-1124/tmp/RESULT.md) |
| `sol-limit-1124` | 涨跌停与后续交易：[REPORT.md](../../tmp/worktree_research_20261124/sol-limit-1124/tmp/limit1124/REPORT.md) |
| `sol-lottery-1124` | 上限/抽样对照：[REPORT.md](../../tmp/worktree_research_20261124/sol-lottery-1124/tmp/max1124/REPORT.md) |
| `sol-margin-1124` | 融资融券与账户执行：[margin_report.md](../../tmp/worktree_research_20261124/sol-margin-1124/tmp/margin_report.md) |
| `sol-micro-1124` | 微盘选股：[MICRO_SIZE_REPORT.md](../../tmp/worktree_research_20261124/sol-micro-1124/tmp/MICRO_SIZE_REPORT.md) |
| `sol-microaudit-1124` | 微盘独立审计及反转挑战：[MICROCAP_INDEPENDENT_AUDIT.md](../../tmp/worktree_research_20261124/sol-microaudit-1124/tmp/MICROCAP_INDEPENDENT_AUDIT.md)、[REPORT.md](../../tmp/worktree_research_20261124/sol-microaudit-1124/tmp/reversal_challenge/REPORT.md) |
| `sol-microguard-1124` | 市场广度与回撤：[BREADTH_REPORT.md](../../tmp/worktree_research_20261124/sol-microguard-1124/tmp/BREADTH_REPORT.md) |
| `sol-peers-1124` | 同伴领先：[REPORT.md](../../tmp/worktree_research_20261124/sol-peers-1124/tmp/peer_lead/REPORT.md) |
| `sol-regret-1124` | 后悔/反事实对照：[REPORT.md](../../tmp/worktree_research_20261124/sol-regret-1124/tmp/regret_1124/REPORT.md) |
| `sol-seeds-1124` | 种子组别共识：[REPORT.md](../../tmp/worktree_research_20261124/sol-seeds-1124/tmp/seed_groups_1124/REPORT.md) |
| `sol-size-1124` | 市值分层与时期稳健性：[SIZE_STUDY_REPORT.md](../../tmp/worktree_research_20261124/sol-size-1124/tmp/SIZE_STUDY_REPORT.md) |
| `sol-style-1124` | 风格匹配：[REPORT.md](../../tmp/worktree_research_20261124/sol-style-1124/tmp/style1124/REPORT.md) |
| `sol-track-1124` | 基准跟踪、动量和时期延伸：[REPORT.md](../../tmp/worktree_research_20261124/sol-track-1124/tmp/REPORT.md)、[era extension](../../tmp/worktree_research_20261124/sol-track-1124/tmp/era_extension/REPORT.md) |
| `sol-turnover-1124` | 换手与成交：[TURNOVER_REPORT.md](../../tmp/worktree_research_20261124/sol-turnover-1124/tmp/TURNOVER_REPORT.md) |
| `sol-value-1124` | 经营现金流价值：[REPORT.md](../../tmp/worktree_research_20261124/sol-value-1124/tmp/REPORT.md)、[OCF_REVIEW.md](../../tmp/worktree_research_20261124/sol-value-1124/tmp/OCF_REVIEW.md) |

报告链接指向镜像内对应路径。原始 worktree 已删除，需复算时先按脚本在镜像或新检出目录中重建，再按协议提供参数，例如：

```powershell
Set-Location D:/code/cnn_full_20260905/cnn/tmp/worktree_research_20261124/sol-micro-1124
python -B tmp/micro_run.py
```

部分运行脚本记录原始 worktree 绝对路径，命中 worktree 为 `sol-blend-1124`、`sol-broad-1124`、`sol-clock-1124`、`sol-div-1124`、`sol-exit-1124`、`sol-independent-1124`、`sol-margin-1124`、`sol-peers-1124`、`sol-seeds-1124` 和 `sol-track-1124`。脚本与证据均未改写；原 worktree 已删除，复算需在镜像内重建目录结构。跨 worktree 输入沿用镜像内 sibling 路径。`D:/code/cnn_full_20260905/cnn/.venv` 和部分 `cnn/logs` 是原主树依赖/模型路径，仍在原位置。

## 隔离与范围

- `sol-size-1124/tmp/excluded_external_probe/` 是独立隔离的外部来源探查，不属于分析输入或结果；仅主树的临时隔离副本已删除。
- 仅排除 `sol-earn-1124/tmp/perf_public_1124/__pycache__/`；未发现来源 `tmp` 内的 `.git`、venv 或其他缓存目录。Git 元数据、各树根目录的虚拟环境均未复制。
- 主树原有 `tmp` 语料留在原地，没有递归复制或改写；29 个非主树的每个 `tmp` 均纳入清单。未移动外部数据；29 个原 worktree 已删除。
- 汇集时逐文件比对源文件与目标文件的 SHA-256，并核对文件长度和修改时间。清单记录归档时点的文件内容；镜像中的文件为当前留存版本。
