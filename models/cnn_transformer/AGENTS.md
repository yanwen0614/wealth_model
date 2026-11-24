# models/cnn_transformer — CNNTransformer

- `model.py` 的 `CNNTransformer.forward` 接收 `[batch, featurenum, seq_len]`，经多窗口 CNN、线性投影、位置编码及 Transformer 编码后返回 `(logits, ret_pred)`。默认 `logits` 为 `[batch, 52]`，开启 `gate_head` 时返回 `(logits, ret_pred, gate)`。
- `train.py` 使用数据集实测维度回填模型的 `featurenum`，显式传值须与实测一致。`seq_len` 和 `num_classes` 分别由窗口配置和标签分箱决定。
- `model.py` 的 `__main__` 使用随机张量做单模型冒烟，无需 Parquet 数据。
