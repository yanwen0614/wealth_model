# backtest/ — 回测适配器与执行契约

- **唯一主入口**：`backtest/cnn_adapter/`（从 `wheels/` 安装锁定的 `backtest-core`；相邻 `../backtest-core` 仅用于开发与构建）。`backtest/legacy.py` 由 `test_engine_legacy_guard.py` 守护禁用，不得在主流程恢复。
- **核心模块**：`predictions.py`（`_ranked_cross_section` 缓存与适配器）、`target_strategy.py`（`CnnTargetOrderStrategy` 滞后带目标持仓与 `buy_eligible_lookup`）、`order_strategy.py`、`runner.py`、`historical_costs.py`（按执行日解析印花税/过户费）、`ca/`（原始价读取、共享 `raw_bytes` LRU、公司行动与执行状态）。
- **性能与口径**：`60c7b7b` 合入后单折热缓存约 `60×` 提速（`bt_warm ~0.39s`）；多config 回测应复用同一份 `build_fold_execution_context`。
- **红线**：`st_verification="unverifiable"`（稀疏 `history_status`）与完整持股期差别化股息税账本门禁仍未解除；遇 `open=0.0` 异常回退 `adjusted_fallback` 时必须显式标注。
- **定向回归**：`test_cnn_adapter_predictions`、`test_raw_market_inputs`、`test_raw_market_provider`、`test_raw_execution_states`、`test_cnn_adapter_regression`、`test_cnn_adapter_rolling_semantics`、`test_cnn_adapter_target_semantics`。
