# log_manager/ — 日志目录创建

- `LoggerManager` 在指定 `log_dir` 下创建 `run_*` 目录，主链路默认位于 `logs/relative/`。`train.py` 回填实测特征维度后，调用 `save_config` 原子写入 `config.json`。
- `Trainer` 从 `config["run_log_dir"]` 读取运行目录，初始化时确保该目录存在。
- 轮转按传入的 `log_dir` 递归扫描 `run_*`，因此以 `logs/` 为根时，`logs/walkforward_d0/F1/run_s42/` 可成为候选，父目录 `walkforward_d0/` 保留。扫描跳过 `KEEP/` 子树，调用方可用 `exclude` 保护当次运行。`collect_rotation_plan` 按默认保留 10 个、总计 2 GiB 计算清单，`prune_old_runs` 仅在显式 `dry_run=False` 时删除。主训练入口不自动轮转。入库边界为 `logs/KEEP/baseline/`，运行期 scaler 与其他训练日志由 Git 忽略。
