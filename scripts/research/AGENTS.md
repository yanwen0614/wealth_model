# scripts/research/ — 研究脚本契约

- **定位**：按折训练、回测评估、因果探针与策略研究入口；人类任务速查见同级 [README.md](README.md)。
- **主入口**：
  - `walkforward_b4060_pit.py`：2026-12 全市场 5,215 股 170 维 T+1 PIT XGBoost + 相对流动性过滤（`--stage {pit,train,backtest,all}`），报告见 [walkforward_b4060_pit_5215_20261226.md](../../docs/research/walkforward_b4060_pit_5215_20261226.md)。
  - `walkforward_b4060_robust.py`：10 种子 `depth=5/6 mcw=150 reg_lambda=30` + 固定树数 `exp_fix100+hy_fix60` + `Tier 2E` 平滑软控仓升级脚本（[报告](../../docs/research/b4060_robust_upgrade_20261226.md)）。
  - `eval_robust_soft_floor.py` / `train_final_b4060_robust.py`：`f100_f60` 控仓底线阶梯（`50% → 0% 空仓`）与全量 25 模型打包脚本（含 `manifest.json` SHA-256 与重载自检）。
  - `hparam_validate_b4060.py`：`B4060_p10` 超参数与排序/执行两阶段稳健性校验脚本（[报告](../../docs/research/hparam_validation_b4060_20261226.md)）。
  - `eval_cash_policy_b4060.py` / `eval_cash_policy_tier2e.py`：空仓/仓位控制 Tier 0–2D 与 Tier 2E 外生风格/两融/国债/行业/大宗择时评估脚本（[报告](../../docs/research/cash_policy_evaluation_b4060_20261226.md)）。
  - `eval_cash_deep_gpu.py` / `eval_cash_joint_rank.py` / `eval_dual_radar_fusion.py` / `train_final_b4060_robust_v2.py`：控仓 GPU 深树与时序网络（[报告](../../docs/research/cash_deep_gpu_20261227.md)）、现金 `[CASH]` 联合排序（[报告](../../docs/research/cash_joint_rank_20261227.md)）、双雷达无前视融合（[报告](../../docs/research/dual_radar_fusion_20261227.md)）及 **`B4060_robust_v2` 28 模型最新基线打包脚本**（[总表](../../docs/research/b4060_robust_v2_baseline_20261227.md)）。
  - `v2_pipeline.py` / `walkforward_train.py` / `walkforward_eval.py` / `walkforward_actions.py` / `walkforward_folds_v2.py`：v2 十折 CNN 滚动协议工具链（`--fold-set {d0,v2}`，默认 `d0`）。
  - `run_fingerprint.py`：`SOURCE_FILES` 绑定的 9 个研究脚本移动/改名时必须同步核对指纹清单。
- **子目录**：
  - [archive_202611_xgb_blend/AGENTS.md](archive_202611_xgb_blend/AGENTS.md)：18 个 2026-11 独立历史探索脚本（无外部代码/测试引用）。
  - `causal_probe/`：合成因果边界探针工具包。
  - `commoninit_capacity_profile/`：共同初始化容量与性能剖析工具包。
- **运行红线**：共享 `.venv` 只读时直接调 `.\.venv\Scripts\python.exe` 并设 `PYTHONPATH`，勿跑 `uv run/sync/install/lock`；严禁在研究脚本中修改 `config/defaults.py` 或吞掉门禁/税前口径声明。
