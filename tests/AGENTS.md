# tests/ — 测试组织与基线契约

- **最小门（无需行情盘与历史证据目录）**：`test_ci_gate`、`tests.unit.data.test_identity`、`tests.unit.data.test_transform_kernel`、`tests.unit.training.test_training_preprocessing`、`tests.unit.data.test_dataset_cache`。
- **全量单测真基线**：1,356 项 `0F/10E/40S`（2026-11-08 实测，需 Temp 下 4 个证据目录就位）；`test_prefix_attestor` / `test_prefix_ledger_verifier` 两项 pin 不符为**故意保留，禁止修绿**。详表见根 `AGENTS.md` §Gotchas。
- **回测核心回归（7 模块，107 项）**：`test_cnn_adapter_predictions`、`test_raw_market_inputs`、`test_raw_market_provider`、`test_raw_execution_states`、`test_cnn_adapter_regression`、`test_cnn_adapter_rolling_semantics`、`test_cnn_adapter_target_semantics`。
- `tests/unit/backtest/test_engine.py` 仅保留文档字符串说明迁移去向（收集 0 用例），勿误删。
