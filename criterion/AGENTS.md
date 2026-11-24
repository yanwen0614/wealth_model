# criterion/ — 训练损失

- 主入口默认通过 `training.factory.build_criterion` 创建 `EMDLoss`，默认 52 类、`p=2`、标签平滑 `0.1`。工厂也支持双头、纯回归和零售损失。
- 默认分类损失接收 `logits[batch, num_classes]` 和 `labels[batch]`。其他模式的参数由 `training.batch._compute_loss` 分派。
