# config/ — 默认配置契约

- `paths.py` 是跨平台数据路径唯一源（Windows 默认 `Z:`，Linux 默认 `~/code/quant-data`，均支持 `QUANT_Z_ROOT` / `QUANT_DATA_ROOT` 及逐项 `QUANT_*` 环境变量覆盖；`join_z(..., is_windows=False)` 使用 `PurePosixPath`）。`DEFAULT_TRAIN_PARQUET` 优先指向存在时的 `v14_panel/...2fb22cbff370.parquet`，否则回退 `990e3d03e1f9.parquet`。
- `defaults.py` 的 `_BASE_CONFIG` 是 `train.py` 主链路的默认配置唯一源：`DEFAULT_PARQUET`（引用 `paths.DEFAULT_TRAIN_PARQUET`）、`DEFAULT_BINS`（51 边界 / 52 类，`linspace(-0.38, 0.38, 51)`）、`CS_RANK=True`、`MKT_FACTORS=True`、默认 `normalize="relative"`、`featurenum=80`（实测为准，不符报错）。
- **红线**：研究实验（如 `B4060_robust_v2`）不得擅自修改 `defaults.py` 或破坏现有 CNN F80 契约；旧 `26c3db036a26` 另列为 `LEGACY_PARQUET_WITH_LOOKAHEAD`。
- 变更默认值后同步更新 `tests/unit/config/test_config_defaults.py`、`tests/unit/config/test_paths.py`、`AGENTS.md` 与 `docs/per_code_normalization_spec.md`。
