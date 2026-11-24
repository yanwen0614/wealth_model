# training/ — 训练编排与组件

- `Trainer` 从 `config["run_log_dir"]` 读取并确保运行目录存在。主训练入口的普通分类路径以验证损失做早停，按折训练脚本默认使用验证 RankIC。
- `factory.build_criterion` 创建损失，`batch._compute_loss` 按模式传参。默认分类损失为 EMD。
- `factory.build_optimizer_scheduler` 默认使用 `CosineWarmup`，也支持 `ReduceLROnPlateau`。早停以 `np.inf` 初始化，`ReduceLROnPlateau` 调用不传 `verbose`。
