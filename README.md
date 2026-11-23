# CNN 股票策略研究

本项目用 CNN-Transformer 给 A 股做截面排序，再通过账户回测检验排序能否转化为可执行的策略收益。**目前没有策略通过正式验收。** 策略须只使用决策时已知的信息，在预先指定的主窗内扣除交易成本、滑点和股息税后收益非负、严格跑赢同期沪深300，并通过半年滚动和参数稳定性验证。任何时刻最多占用 10 只股票的名额，按实际持仓、锁定仓位、未上市权益和活跃买单涉及的股票去重计算。现有数据截至 2026-09-30，正式前瞻验证使用此后未参与选参的新数据。

## 策略现状

- **证据最完整的是事前固定的排名带基线 `target(100,500)`。** 收盘按预测收益排序，从前 100 名中为最多 10 个槽位补仓，新增买单按现金预算等额分配。已有持仓跌出前 600 名时发出卖单，订单在下一交易日开盘按市场规则执行。H10 衡量未来 10 个交易日的标签收益，持仓期限由退出规则决定。半年训练、半年验证用 RankIC 选轮，再用下一半年做账户测试。RankIC 衡量排序质量，经济验收使用账户净值与同期基准。[预注册主档](docs/research/walkforward_prereg_v2_20261109.md) · [半年验证协议与结果](docs/research/walkforward_v2_halfyear_results_20261112.md)
- **半年十折账面联合通过 6/10，离 8/10 门槛仍差两折。** 一折须同时满足账面收益非负、严格跑赢同期沪深300和持仓计数不超 10。十折账面累计收益中位数为 **+13.17%**。最好 F5 **+40.59%** 对 **+8.87%**，最差 F7 **−25.48%** 对 **−4.00%**，F7 最大回撤 **45.16%**。退市陈旧估值归零的静态情景下仅 **5/10**，七点参数稳定性未通过。股息按税前处理。账本重建的持仓、锁定仓位和未上市权益并集峰值为 10，含活跃买单的全程占用及源数据时点可得性仍待验证。[逐折结果与证据边界](docs/research/walkforward_v2_halfyear_results_20261112.md)
- **事后扫参和连续账户各有独立口径。** 同一半年协议的 18 点网格中，`target(100,0)` 账面最高 **7/10**，该点归零后 **6/10**，未晋级。多年扩展训练（expanding）的固定主档也为 **6/10**。其五年跨折连续账户累计 **+89.20%**、年化 **+13.58%**，同期沪深300年化 **+0.23%**。该账户沿用上一折仓位与现金，期末含约 **27.6 万元**不可交易持仓估值，股息按税前处理。半年逐折结果每折重置资金，两类结果应分别报告。[半年网格](docs/research/walkforward_v2_halfyear_results_20261112.md) · [扩展训练与连续账户](docs/research/walkforward_v2_results_20261110.md)
- **次选与对照。** 固定分批的「买三批／卖一批」「买一批／卖两批」「买三批／卖两批」分别账面通过 **6/10、5/10、5/10**。每日等权滚动 Top10 通过 **2/10**。历史树模型在与旧 CNN 的对比中排序更强，新 F80 主链路的策略收益仍未验证。[固定分批](docs/research/halfyear_four_arm_band10_results_20261114.md) · [滚动 Top10](docs/research/walkforward_v2_halfyear_results_20261112.md#42-rollingtop_n-变体) · [历史模型对比](docs/prediction_target_and_tree_2026.md)
- **当前研究优先项是让模型共同学习选股和仓位动作。** 0017 单折全候选回放中，联合学习策略 **−15.04%**、零更新对照 **−25.98%**、沪深300 **−14.35%**。联合策略已保存，零更新对照可由共同初始化 0015 重建，冻结编码器的训练臂更新超时。回放使用已确认存在财务前视的输入，股息按税前处理。正式验证仍待重建数据及完成训练交付。[0017 结论](docs/archive/f3_0017_full_candidate.md) · [当前实验计划](docs/research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)

## 默认训练配置

`train.py` 读取 Parquet。以下是当前代码默认值，半年基线的冻结运行参数见对应报告。

当前默认契约（与 `config/defaults.py` + `data/schema.py` + `data/scaler.py` 一致）：

- 默认读取 `train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet`，Windows 根为 `Z:/dev/train_data_t1_v2/`，其他平台根为 `data/test/train_data/`，并过滤 `is_trading=False` 的合成行。当前默认文件的财务列仍待重建。旧 `…20260831_26c3db036a26.parquet` 列为 `LEGACY_PARQUET_WITH_LOOKAHEAD`，供历史复现。
- 默认 **relative 归一化**（`NORMALIZE=relative`，`RelativeScaler` 无状态/无 fit；`per_code`/`rolling` 需显式 `--normalize` opt-in，rolling 默认 scope `e5`）。
- 默认模型输入为 `F=80`：52 个 raw feature（`P18+R16+N12+G6`，列序 `P→R→N→G`）+ 1 个共享 `g9_observed_mask` + 16 个 `cs_*` 截面 rank 列 + 11 个 `mkt_*` 市场因子列；`close` 已解禁进 P 组（relative 分母 `close[t-1]`）。`--no-cs_rank --no-mkt-factors` 回到 `F=53`（52+1 mask）。历史 schema：`F=69`（51 raw + 18 逐列 mask，或 52+1+16 cs）、`F=45`（39+6 mask）、`F=55`。
- 序列长度 `T=60`，预测 horizon=10；标签收益为 `open[t+1+horizon]/open[t+1]-1`（即 T+1 open 到 T+11 open）。
- `BINS` 含 51 个边界（`linspace(-0.38,0.38,51)`），对应 `C=52` 个类别。
- 时序切分默认：训练 `2013-01-01~2025-06-30` / 验证 `2025-07-01~2025-12-31` / 测试 `2026-01-01~`。
- scaler 只在训练集 fit（`per_code` 模式落盘 `logs/scaler_per_code.pkl`，验证集复用；`relative` 默认无 scaler/state）。
- 回测入口在 `backtest/cnn_adapter/`，默认基准为沪深300（`000300.SH`）。统一费用为双边佣金万2（每笔最低5元）、卖出印花税万5、双边过户费万1，常量见 `backtest/cnn_adapter/common.py` 的 `UNIFIED_*`。各历史运行的实际费率见对应报告。
- `scripts/frozen/*` 为冻结归档（自 `scripts/h10_rolling/*` + `scripts/wf_xgb_cs.py` 迁入，READ ONLY）：生产代码禁 import，复现命令见 `scripts/frozen/README.md`。

当前运行契约见 [AGENTS.md](AGENTS.md)，归一化细节见 [per-code 归一化规范](docs/per_code_normalization_spec.md)。[README_TRAINING_CHAIN.md](README_TRAINING_CHAIN.md) 是历史交付快照，其中旧数据路径、参数和冒烟记录不作为当前默认或共同初始化完成证据。
