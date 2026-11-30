# models/ — 已精简为 cnn_transformer 唯一实现

- `models/__init__.py` 仅 `# package marker`，旧 `attention.py`/`cnn_lstm_attention.py` 在 `e69a47b` 删除。
- 主链路模型为 `cnn_transformer/model.py` 的 `CNNTransformer`。配置占位 `featurenum` 由 `dataset.num_features` 覆盖，`train.py --featurenum` 显式值须与实测相符。当前默认 `F=80`，旧 checkpoint 要按列清单与变换身份核对。[输入维度](../docs/per_code_normalization_spec.md#输入维度)
- 改结构优先看 `inception_blocks.py:7` `LightInceptionBlock1D`（`kernels [1,3,5,7,10]` 驱动通道分配）与 `model.py:9` `PositionalEncoding`。
