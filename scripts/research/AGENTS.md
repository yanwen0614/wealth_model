# scripts/research/ — 研究脚本契约

- **定位**：按折训练、回测评估、因果探针与策略研究入口；人类任务速查见同级 [README.md](README.md)。
- **主入口**：
  - `train_final_b4060_robust_v2.py`：`B4060_robust_v2` 主基线封包脚本（28 模型 `6.86 MB`：20 选股树 + 5 `xgb_d2_def_es` + 3 `C_attn_lam050`，含 SHA-256 与 `2026-12-18` 自检；[总表](../../docs/research/b4060_robust_v2_baseline_20261227.md)）。
  - `walkforward_b4060_pit.py`：全市场 5,215 股 170 维 T+1 PIT XGBoost + 相对流动性过滤（`--stage {pit,train,backtest,all}`；[报告](../../docs/research/walkforward_b4060_pit_5215_20261226.md)）。
  - `walkforward_b4060_robust.py` / `eval_robust_soft_floor.py` / `train_final_b4060_robust.py`：10 种子固定树数 `exp_fix100+hy_fix60` 与平滑控仓底线阶梯评估（`50% → 0%`；[报告](../../docs/research/b4060_robust_upgrade_20261226.md)）。
  - `hparam_validate_b4060.py`：选股树超参数与排序标签稳健性校验（[报告](../../docs/research/hparam_validation_b4060_20261226.md)）。
  - `eval_cash_policy_b4060.py` / `eval_cash_policy_tier2e.py`：仓位控制规则与外生风格/两融/国债/行业/大宗择时评估（[报告](../../docs/research/cash_policy_evaluation_b4060_20261226.md)）。
  - `eval_cash_deep_gpu.py` / `eval_cash_joint_rank.py` / `eval_dual_radar_fusion.py`：控仓 GPU 深树与时序网络（[报告](../../docs/research/cash_deep_gpu_20261227.md)）、现金 `[CASH]` 联合排序（[报告](../../docs/research/cash_joint_rank_20261227.md)）、无前视双雷达融合评估（[报告](../../docs/research/dual_radar_fusion_20261227.md)）。
  - `v2_pipeline.py` / `walkforward_train.py` / `walkforward_eval.py` / `walkforward_actions.py` / `walkforward_folds_v2.py`：v2 十折 CNN 滚动协议工具链（`--fold-set {d0,v2}`，默认 `d0`）。
  - `run_fingerprint.py`：`SOURCE_FILES` 绑定的 9 个研究脚本移动/改名时必须同步核对指纹清单。
- **子目录**：
  - [archive_202611_xgb_blend/AGENTS.md](archive_202611_xgb_blend/AGENTS.md)：18 个 2026-11 独立历史探索脚本（无外部代码/测试引用）。
  - `causal_probe/`：合成因果边界探针工具包。
  - `commoninit_capacity_profile/`：共同初始化容量与性能剖析工具包。
- **运行红线**：共享 `.venv` 只读时直接调 `.\.venv\Scripts\python.exe` 并设 `PYTHONPATH`，勿跑 `uv run/sync/install/lock`；严禁在研究脚本中修改 `config/defaults.py` 或吞掉门禁/税前口径声明。
