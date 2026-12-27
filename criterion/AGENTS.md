# criterion/ — 训练损失

- 主入口默认通过 `training.factory.build_criterion` 创建 `EMDLoss`，默认 52 类、`p=2`、标签平滑 `0.1`。工厂也支持双头、纯回归和零售损失。
- 默认分类损失接收 `logits[batch, num_classes]` 和 `labels[batch]`。其他模式的参数由 `training.batch._compute_loss` 分派。
- `gate_loss.py` 提供 `GateLoss`（交易门头加权 BCE，默认 `pos_weight=0.5`）：接收 sigmoid 概率 `gate_pred[batch]`（`[0, 1]`）和二元标签 `gate_target[batch]`（`{0, 1}`），仅在 `gate_head=True` 时启用。
