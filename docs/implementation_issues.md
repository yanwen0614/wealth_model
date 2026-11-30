# 实现差异与已知限制

## CI 最小门缺少运行依赖

**仍存在。** 本地使用 [AGENTS.md 的最小门](../AGENTS.md#commands)验证已有环境。

GitHub Actions 使用 Python 3.12，安装步骤只有 Ruff、pytest 和 coverage。五个最小门测试模块的直接和间接导入还需要 NumPy、pandas、PyArrow、PyTorch、scikit-learn 和 tqdm。干净环境缺少这些包时，pytest 会在收集阶段失败。流程还执行了两次同一组测试，第二次才收集三模块覆盖率。`--num_workers 0` 在 workflow 中是注释，测试靠用例自身设置 worker 数。[CI workflow](../.github/workflows/ci.yml#L8-L30) · [最小门测试](../tests/unit/test_ci_gate.py#L66-L96) · [数据集导入](../data/dataset.py#L14-L18) · [Trainer 导入](../training/trainer.py#L7-L13)

## 回测帮助和产物说明误写费率及退出时点

**仍存在于说明。** 费率以实际配置字段为准，退出时点以订单和策略实现为准。

CLI 默认过户费按成交额双边各收 `0.00001`，即万 0.1。帮助和 `metrics.json` 的说明写成万 1，按这个说明手工传入 `0.0001` 会把过户费提高 10 倍。复核具体运行时应读产物的 `transfer_rate` 数值。rolling 的产物说明还写成到 `T+1+horizon` 开盘卖出，实际会逐日对当日 Top-N 之外的持仓发卖单。`horizon` 用于预测与标签期限。文件头也仍称 target 接线是占位，而该入口已调用 target runner。[费率常量](../backtest/cnn_adapter/common.py#L32-L39) · [产物说明](../scripts/run_backtest.py#L45-L63) · [CLI 帮助](../scripts/run_backtest.py#L441-L450) · [rolling 订单](../backtest/cnn_adapter/order_strategy.py#L345-L360) · [target 调用](../scripts/run_backtest.py#L330-L372)

## 训练日志写死 Parquet 截止日期

**仍存在于日志。** 数据覆盖以选定 Parquet 为准。

主入口在打印预留测试区间时固定附加「当前 parquet 至 2025-12-31，暂为空」。默认 Parquet 文件名覆盖到 2026-09-30，指定自定义文件时也会打印同一句。该入口只构建训练和验证 loader，这条日志没有检查测试集是否为空。[默认数据](../config/defaults.py#L14-L33) · [loader 创建](../train.py#L480-L496) · [测试区间日志](../train.py#L535-L545)

## 默认预热截面依赖起始日后的成员

**默认仍受限。** 支持条件满足时，可显式启用 `past_only_v1`。

监督训练默认选用 `legacy_future_live_v1`。它先用起始日及之后的证券集合筛选此前的预热行，再算逐日截面排名和市场因子。即使单只证券的历史输入相同，之后出现或消失的其他证券也可能改变它的早期截面特征。按折训练支持显式使用 `past_only_v1`，目前限于 `relative`、`seq_len=60` 且关闭缓存。旧配置的复现仍需按其原成员规则读取。[训练默认](../train.py#L310-L330) · [模式约束](../data/reader.py#L79-L102) · [预热成员筛选](../data/reader.py#L418-L444) · [截面计算](../data/reader.py#L575-L590) · [前缀不变性回归](../tests/unit/scripts/test_walkforward_context_membership.py#L80)

## 轮转源码注释仍称只扫描顶层

**源码注释仍有偏差。** [日志运行约定](../log_manager/AGENTS.md)已说明递归范围。

`log_manager` 文件头写着只有顶层 `run_*` 可轮转，实际会递归扫描传入目录，跳过 `KEEP/` 子树。以 `logs/` 为根时，按折实验下的 `run_s42/` 也可进入待删清单。默认 dry run 只列计划，显式执行删除时仍会保护 `exclude` 指定的目录。[文件头注释](../log_manager/__init__.py#L9) · [轮转实现](../log_manager/__init__.py#L151-L219)
