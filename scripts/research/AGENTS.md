# scripts/research/ — 研究脚本契约

- **定位**：按折训练、回测评估、因果探针与策略研究入口；人类任务速查见同级 [README.md](README.md)。
- **主入口**：
  - `walkforward_b4060_pit.py`：2026-12 全市场 5,215 股 170 维 T+1 PIT XGBoost + 相对流动性过滤（`--stage {pit,train,backtest,all}`），报告见 [walkforward_b4060_pit_5215_20261226.md](../../docs/research/walkforward_b4060_pit_5215_20261226.md)。
  - `v2_pipeline.py` / `walkforward_train.py` / `walkforward_eval.py` / `walkforward_actions.py` / `walkforward_folds_v2.py`：v2 十折 CNN 滚动协议工具链（`--fold-set {d0,v2}`，默认 `d0`）。
  - `run_fingerprint.py`：`SOURCE_FILES` 绑定的 9 个研究脚本移动/改名时必须同步核对指纹清单。
- **子目录**：
  - [archive_202611_xgb_blend/AGENTS.md](archive_202611_xgb_blend/AGENTS.md)：18 个 2026-11 独立历史探索脚本（无外部代码/测试引用）。
  - `causal_probe/`：合成因果边界探针工具包。
  - `commoninit_capacity_profile/`：共同初始化容量与性能剖析工具包。
- **运行红线**：共享 `.venv` 只读时直接调 `.\.venv\Scripts\python.exe` 并设 `PYTHONPATH`，勿跑 `uv run/sync/install/lock`；严禁在研究脚本中修改 `config/defaults.py` 或吞掉门禁/税前口径声明。
