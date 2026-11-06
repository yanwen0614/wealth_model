# D0 完整日历口径结果（2026-11-06）

本文件是 D0 在**完整日历**口径下的权威结果，与 `d0_halfyear_20261106.md`（旧标签耦合口径）
并列。两套口径的**声明窗基准完全相同**，差异只在策略能参与的交易日范围。

## 1. 口径差异

| | 旧（标签耦合） | 新（完整日历） |
|---|---|---|
| 预测样本入选 | 要求 `t+1+H` 标签可用 | 只要求历史窗口完整 |
| 实际信号终点 | 声明窗末 − 11 个交易日 | 声明窗末 |
| 产物 | `logs/walkforward_d0/`（preds）+ `logs/walkforward_d0_peakfix/`（回测） | `logs/walkforward_d0_fullcalendar/`（preds）+ `logs/walkforward_d0_fullcalendar_bt/`（回测） |
| 每折额外覆盖 | — | +11 个交易日 |

根因：`data/reader.py` 原先把特征窗口与标签生成耦合，
`max_s = n - seq_len - horizon` 让推理继承了训练侧的标签要求。
现由 `ParquetDataConfig.require_labels` 分流（`False` 时 `max_s = n - seq_len + 1`）。

## 2. 逐折结果（target 主参数 100/500，raw 价 + historical 费率）

| 折 | 旧年化 / 超额 | **新年化 / 超额** | Δ年化 | 实际窗 end |
|---|---|---|---|---|
| F1 | −20.77% / +6.44pp | **−25.08% / +2.13pp** | −4.31pp | 2022-03-31 |
| F2 | +14.24% / +34.76pp | **+5.29% / +25.81pp** | −8.95pp | 2022-09-30 |
| F3 | +42.88% / +23.84pp | **+40.25% / +21.21pp** | −2.63pp | 2023-03-31 |
| F4 | +3.90% / +22.41pp | **+5.09% / +23.60pp** | +1.19pp | 2023-09-28 |
| F5 | −27.41% / −19.32pp | **−30.09% / −22.00pp** | −2.68pp | 2024-03-29 |
| **F6** | **−25.25% / −49.88pp** | **+0.16% / −24.48pp** | **+25.40pp** | **2024-09-30** |
| F7 | +94.23% / +111.32pp | **+87.53% / +104.62pp** | −6.70pp | 2025-03-31 |
| F8 | +56.15% / +15.27pp | **+43.44% / +2.55pp** | −12.72pp | 2025-09-30 |

八折 `benchmark_actual.end == declared.end`（完整日历生效）；
八折 peak 全部 = 10（23 点网格 184 行无一超限，rolling violations 全 0）。

**除 F4 与 F6 外，其余六折在补上末端 11 天后普遍变差**（F2 −8.95pp、F8 −12.72pp、
F7 −6.70pp、F1 −4.31pp、F5 −2.68pp、F3 −2.63pp）。补上的 11 个交易日本身对策略是负贡献。

## 3. §5 判据（target 主参数）

| # | 判据 | 阈值 | 旧口径 | **新口径** |
|---|---|---|---|---|
| 1–3 | 逐折 ret≥0 / excess>0 / peak≤10 | 每折 | 5/8 | **5/8**（F2/F3/F4/F7/F8） |
| 4 | 通过折数 | ≥7/8 | 5/8 ❌ | **5/8 ❌** |
| 5 | 负超额折数 | ≤3 | 2 ✅ | **2 ✅**（F5、F6） |
| 6 | 剔除最佳折后均值超额 | >0 | +4.79pp ✅ | **+4.12pp ✅** |
| 7 | 邻域超额全同号 | 全折 | True ✅ | **False ❌** |
| 8 | 参数排名 Spearman 均值 | ≥0.5 | +0.419 ❌ | **+0.392 ❌** |
| 9 | 邻域平台极差 | ≤0.15 | 0.2163 ❌ | **0.2426 ❌** |

**新口径下 #4/#7/#8/#9 全部不通过，比旧口径更差**（旧口径 #7 通过）。

rolling 模式（topn=10）：`#4=2/8` ❌、`#5=4` ❌、`#6=−11.48pp` ❌、
`#7=True` ✅、`#8=+0.775` ✅、`#9=0.0778` ✅。

**执行状态门禁**：`formal_execution_gate_passed=False`，`st_verification=unverifiable`，
`formal_acceptance=hypothesis_only`。§5 只适用于假设性机制回测。

## 4. F6 的性质变化（关键）

| 项 | 旧 | 新 |
|---|---|---|
| 策略年化 | −25.25% | **+0.16%** |
| 声明窗基准 | +24.64% | +24.64% |
| 实际窗基准 | **−23.17%**（止于 09-11） | **+24.64%**（覆盖到 09-30） |
| `excess_declared` | **−49.88pp** | **−24.48pp** |
| `excess_actual` | −2.07pp | −24.48pp |

旧口径下 F6 的「−49.88pp」中约 25pp 来自**窗口覆盖缺口**（策略未参与
2024-09-11 后的政策行情暴涨段）。修复后缺口消失，剩余 **−24.48pp 是真实的跑输强基准**：
策略在 2024-04~09 的大盘上涨行情里只赚 0.16%，几乎没有 beta 暴露。

**这是策略设计问题（上涨行情中缺乏暴露），不是数据或执行缺陷。**
不应解释为「策略在牛市反向选股」——它没有反向，只是没有参与。

## 5. 重推理的数值一致性（验收证据）

八折新增 428,342 样本 = 尾部 427,796 + 个股缺标签 546。
`missing=0`，八折全部 100% 覆盖声明窗。

| 项 | 结果 |
|---|---|
| 共同样本最大分数差 | 1.4e-05（F2/F4，集中在 `688981.SH` / `689009.SH` 科创板高价股） |
| 中位差 | 1.6e-09 ~ 2.0e-09 |
| 超 1e-6（告警线） | F2 115 条、F4 148 条，其余 0 |
| 超 1e-4（中止线） | **0** |
| 买入前缀（前 20）变化 | **八折全 0** |
| 退出成员（18 个阈值）变化 | **八折全 0** |

**根因（已实测）**：该模型在当前后端配置下对 **batch 形状**存在数值敏感性。
- 固定 batch 形状与位置、只更换其他 63 条样本内容 → 输出差 **0.000e+00**
- batch=1 vs batch>1 → logits 差约 **7.5e-4**（8/64/256/512/1024 彼此几乎相同）

即 batch>1 与 batch=1 走不同算子路径，**尚未定位到具体算子**。
这不是 `require_labels` 的语义差异，也不影响任何策略边界。

## 6. 新账户权益暴露复查

用新 preds 重跑（未继承旧结论）：八折 **58 条隔离事件、0 暴露**。

持仓路径确实改变：F6 共同持有日 818 个，其中 **445 个持仓日股数变化、342 个新增、222 个消失**；
F1 旧持仓全保留、多 107 个新持有日。

隔离事件数不变的原因：所有 `ex_date` 落在 2024-05-14~08-01，新增信号日（09-12 起）内无隔离事件；
但 `admitted_events` 从 3,725 → 3,921，说明上下文确实重算。

**边界**：限定「本次账户 + 已核查事件日期假设下未发现暴露」，不外推。

## 7. 结论

**D0 在两种口径下都是 5/8，均未达到 §5 要求（≥7/8）。**

完整日历修正让评估更真实，结果是**更差**：新增的 11 个交易日对策略整体是负贡献，
且 #7/#8/#9 参数稳定性判据在新口径下也全部失败。

当前主要矛盾已不是「评估口径缺陷」（已修复），而是**策略本身缺少稳定的多头 alpha**：
- F6 在上涨行情中跑输 24.48pp，说明缺乏 beta/趋势暴露
- 六折在补上末端 11 天后变差，说明策略在趋势延续段表现差
- #8 Spearman 0.392、#9 极差 0.2426，说明参数排序不稳定

## 8. 产物与复现

```powershell
# 重推理（GPU，八折约 16 分钟）
uv run --project . python -m scripts.research.walkforward_fullcalendar `
  --folds F1 F2 F3 F4 F5 F6 F7 F8 --device cuda --batch_size 1024 --max_codes 0

# 重验收（不重跑推理）
uv run --project . python -m scripts.research.walkforward_fullcalendar `
  --revalidate-only --folds F1 F2 F3 F4 F5 F6 F7 F8

# 回测（每折）
uv run --project . python -m scripts.research.walkforward_eval --fold F6 --backtest `
  --preds logs/walkforward_d0_fullcalendar/F6/preds.npz `
  --out-root logs/walkforward_d0_fullcalendar_bt

# 判据汇总
uv run --project . python -m scripts.research.walkforward_eval --summary `
  --out-root logs/walkforward_d0_fullcalendar_bt
```

产物：
- `logs/walkforward_d0_fullcalendar/{F1..F8}/{preds.npz, preds_meta.json}` + `manifest.json`
- `logs/walkforward_d0_fullcalendar_bt/{F1..F8}/backtest.json` + `summary.json`
- `logs/isolated_equity_exposure_fullcalendar/exposure.json`
