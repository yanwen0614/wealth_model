# config/ — 默认配置契约

- `defaults.py` 的 `_BASE_CONFIG` 是 `train.py` 主链路的默认配置唯一源：`DEFAULT_PARQUET`（Windows 根 `Z:/dev/train_data_t1_v2/`）、`DEFAULT_BINS`（51 边界 / 52 类，`linspace(-0.38, 0.38, 51)`）、`CS_RANK=True`、`MKT_FACTORS=True`、默认 `normalize="relative"`、`featurenum=80`（实测为准，不符报错）。
- **红线**：研究实验（如 `B4060_p10` PIT XGBoost）不得擅自修改 `defaults.py` 或破坏现有 CNN F80 契约；旧 `26c3db036a26` 另列为 `LEGACY_PARQUET_WITH_LOOKAHEAD`。
- 变更默认值后同步更新 `tests/unit/config/test_config_defaults.py`、`AGENTS.md` 与 `docs/per_code_normalization_spec.md`。
