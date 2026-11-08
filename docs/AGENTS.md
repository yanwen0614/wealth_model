# docs/ — 归一化决策留档

- `per_code_normalization_spec.md` 为归一化决策唯一事实源（P/R/N/G 分组 + relative/asinh/clip/robust/winsor/mask，正文含**历史** G1~G9 说明），与 `data/schema.py` `FEATURE_GROUPS`、`data/scaler.py` `COLUMN_RULES`/`data/rolling_scaler.py` 实现一一对应；改分组先改此表。
- `README.md` 为文档导航唯一入口（含活跃研究线 `walkforward_prereg_20261101.md` / `causality_audit_20261101.md` / `neighborhood_validation_20261031.md` / `data_boundary_20261101.md` 与 `agent/handoff-*.md`）；新增文档先在此登记。
- 活跃研究线脚本在 `scripts/research/`：`walkforward_folds.py`（折定义）、`walkforward_train.py`（按折训练）、`walkforward_eval.py`（逐折回测 + §5 判据 `summary.json`）、`walkforward_period.py`（全期 `period_summary.json`，matched/continuous 双口径）、`walkforward_fullcalendar.py`（完整日历重推理，`--run-dir` 参数化）、`walkforward_continuous.py`（连续账户，跨八折不重置资金）、`neighborhood_validation.py`、`staged_policy_sweep.py`；说明见 `scripts/research/README.md`。
- `img/` 产物图不入库；`README_TRAINING_CHAIN.md` 根级仍为新人链路说明，与本 spec 互补。
