# scripts/ — 脚本总览与子目录契约

- 人类阅读说明见同级 [README.md](README.md)（部分早期 `F45/horizon=5` 口径已过时，以根 `AGENTS.md` 为准）。
- **顶层通用脚本**：评估/推理辅助（`eval_bins_mapping.py`、`plot_topn_curve.py`、`run_backtest.py`、`multi_seed_train.py`、`recompute_bins.py`、`analyze_preds.py` 等）。`build_ohlc_path.py` 仅历史兼容，现行回测直读真实 OHLC。
- **子目录**：
  - `research/`：`B4060_robust_v2` 基线打包、双雷达控仓、PIT、消融与滚动验证研究脚本，开发契约见 [research/AGENTS.md](research/AGENTS.md)。
  - `frozen/`：**只读冻结归档**（`h10_rolling/*` + `wf_xgb_cs.py`），生产代码禁 import。
  - `githooks/`：仓库本地 git hooks。
