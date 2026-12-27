# `archive_202611_xgb_blend/` — 2026-11 XGB/CNN 混合与 F71 `past_only` 探索脚本归档

本目录收录 2026-11 月下旬 `exp/xgb-cnn-blend` 与纯 F71 `past_only_v1` 探索轮次的 **18 个独立脚本**（自 `scripts/research/` 顶层通过 `git mv` 迁入，保留完整历史；无生产代码、测试或 `run_fingerprint.py` 引用它们）。

- **说明与结论**：[f71-pastonly-verification-report-20261128.md](../../../docs/agent/f71-pastonly-verification-report-20261128.md) · [handoff-exp-xgb-cnn-blend-20261127.md](../../../docs/agent/handoff-exp-xgb-cnn-blend-20261127.md)
- **当前主线 PIT 复现入口**：[`../walkforward_b4060_pit.py`](../walkforward_b4060_pit.py)

| 类别 | 脚本 |
|---|---|
| 缓存与探针 | `build_f71_pastonly_cache.py`、`build_f80_cache.py`、`verify_causality_probe.py` |
| 轮次信号与融合 | `exp_v2_10fold.py`、`exp_xgb_cnn_blend.py`、`exp_round2_signals.py`、`exp_round3_signals.py`、`exp_round3_exec.py`、`exp_round4_final_blend.py`、`run_r3b_backtests.py` |
| F71 与高原扫描 | `run_f71_cnn_pipeline.py`、`exp_f71_pastonly.py`、`exp_f71_hyperparam_plateau.py`、`exp_f71_winner_plateau.py`、`exp_multiparam_plateau.py`、`exp_plateau_scan.py` |
| 审计快照 | `audit_f71_winner_7thr.py`、`audit_round4_winner.py` |

> 各脚本内 `logs/exp_*` 输出目录引用保持原样；如需复现，请以 `python scripts/research/archive_202611_xgb_blend/<script>.py`（或对应 `-m` 模块路径）调用，且须核对历史数据边界（原 `990e3d03e1f9` 含财务公告日前视）。
