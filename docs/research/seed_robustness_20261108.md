# 多 seed 稳健性：单折双 seed 对比（进行中）

日期：2026-11-08　类型：**种子敏感性诊断**（只回测 + 单折训练）

## 0. 为什么做这个

验收标准要求「滚动验证 + 参数稳定性」，D0 主跑只有 **seed=42**。本文补第二个种子，
检验**同一折、同一协议、同一超参**下换种子是否会改变结论。

**边界（必须先读）**：
- 本文只做**单折双 seed**，**不是**完整多 seed 矩阵（那需要 8 折 × 3 seed = 16 折训练）。
- 单折结果不得外推为「策略稳健」或「策略不稳健」。
- 不按结果挑 seed 或挑折。已跑 F1；F5 在跑（结果见 §4）。

## 1. 复现口径（与 seed=42 严格一致）

| 项 | 值 |
|---|---|
| 协议 | `--train_protocol half_year`（训练 6 个月、val 6 个月、test 6 个月） |
| 训练窗 F1 | 2020-10-01 ~ 2021-03-31 |
| val 窗 F1 | 2021-04-01 ~ 2021-09-30 |
| test 窗 F1 | 2021-10-01 ~ 2022-03-31 |
| 早停 | val RankIC，patience=5，max_epochs=50 |
| 其余超参 | 与预注册主跑相同（batch 256 / lr 3e-4 / d_model 256 / 4 层 / kernels [1,3,5,7,10]） |
| 推理 | `require_labels=False`，覆盖完整声明窗 |
| 回测 | 原始价、`fee_mode=historical`、`st_policy=roster`、买入带 100/卖出缓冲 500 |

> **踩坑记录**：首次启动漏了 `--train_protocol half_year`，默认 `expanding` 使训练集从
> 407,764 膨胀到 925,965，触发 OpenBLAS 内存分配失败。补齐后训练集恢复为 407,764，
> 与 seed=42 完全一致。

## 2. F1：seed=42 vs seed=123

### 2.1 训练阶段

| 指标 | seed=42 | seed=123 |
|---|---:|---:|
| best_epoch | 5 | 4 |
| best val RankIC | +0.007249 | **+0.013755** |
| epochs_run | 10 | 9 |
| 训练集样本 | 407,764 | 407,764 |
| 验证集样本 | 457,593 | 457,593 |

val RankIC 逐 epoch 轨迹**差异明显**：

```
seed=42 : [-0.0170, +0.0064, +0.0059, +0.0008, +0.0072, -0.0006, +0.0070, +0.0016, -0.0021, -0.0002]
seed=123: [+0.0096, -0.0146, +0.0057, +0.0138, +0.0034, +0.0101, +0.0055, +0.0070, +0.0097]
```

首个 epoch 的 val RankIC 符号就相反，说明初始化对早期轨迹影响大。

### 2.2 测试窗（主参数 target 100 / sell_buffer 500）

| 指标 | seed=42 | seed=123 | 差值 |
|---|---:|---:|---:|
| 累计收益 | −13.13% | −11.23% | **+1.90pp** |
| 年化收益 | −25.08% | −23.62% | +1.46pp |
| 超额（同窗基准） | +2.13pp | **+3.59pp** | +1.46pp |
| 峰值持仓 | 10 | 10 | 0 |
| Sharpe | −0.781 | −0.924 | −0.144 |
| 最大回撤 | 24.42% | 26.01% | +1.59pp |
| 换手 | 5.450 | 5.423 | −0.027 |

**两 seed 的符号与量级一致**：都是负收益、都跑赢基准（基准 −27.21%）、峰值持仓都是 10。

### 2.3 关键：选股名单几乎不重合

| 指标 | 值 |
|---|---:|
| 共同交易日 | 108 |
| Top10 重合度 均值 | **8.6%** |
| Top10 重合度 中位 | 10.0% |
| Top10 重合度 最大 | 50.0% |
| **完全相同**的天数 | **0 / 108** |

**两个 seed 每天选出的股票几乎完全不同**（平均只重合 0.86 只）。

### 2.4 测试窗 IC

| seed | 日均 RankIC | 中位 | 正 IC 日占比 | IC 标准差 |
|---|---:|---:|---:|---:|
| 42 | **+0.0057** | −0.0068 | 43.5% | 0.1098 |
| 123 | **+0.0415** | +0.0061 | 51.9% | 0.1066 |

## 3. 解读（严格限定）

1. **F1 的收益接近不能归因于「稳定的选股能力」。** 两 seed 的 Top10 重合度只有 8.6%，
   却都得到 −11%~−13% 的收益。若存在强选股信号，名单不应几乎不重叠。
2. **F1 的超额为正更像市场环境的结果。** 该窗沪深300 跌 −27.21%，而策略满仓 10 只、
   持有期约 18 日，绝对亏损被「少跌」转化为正超额。这与「选股 alpha」是不同来源。
3. **种子敏感性真实存在但方向一致。** val RankIC 轨迹差异大（首 epoch 符号相反），
   测试窗 IC 从 +0.006 到 +0.042（7 倍差），但**收益符号与达标方向未翻转**。
4. **不能据此宣布稳健。** 单折、双 seed、且该折本身收益为负。真正的多 seed 矩阵
   （8 折 × 3 seed）未做。

## 4. F5（进行中）

F5 是 D0 最差折（−15.89%、跑输 22.00pp）。用它检验种子敏感性的**失败侧**更有意义：
若 seed=123 的 F5 仍大幅跑输，说明该折的失败不是种子偶然。

结果将在本节补齐（含与 seed=42 的逐项对比、Top10 重合度、测试窗 IC）。

## 5. 对验收的影响

- 验收标准 §3 要求「参数稳定性分析」。本文提供的是**种子稳定性**的一个切片，
  **不等于**参数稳定性（后者指最优参数邻域内收益相近，见 §5 判据 #7/#9）。
- `#7 邻域同号 = false`（6 点网格）与 `#9 平台极差 0.2426`（>0.15）**仍未通过**，
  本诊断不改变这两条结论。
- **正式验收结论不变：未通过。**

## 6. 产物

| 路径 | 内容 |
|---|---|
| `logs/walkforward_seed123/F1/run_s123/` | seed=123 F1 训练（`best_model.pth` / `epoch_metrics.json` / `run_identity.json`） |
| `logs/walkforward_seed123/F1/preds.npz` | seed=123 F1 测试窗预测（完整声明窗） |
| `logs/walkforward_seed123/F1/backtest.json` | seed=123 F1 回测（含预注册网格） |
| `logs/seed_compare/F1.json` | 双 seed 对比汇总（含 Top10 重合度与 IC） |
| `tmp/seed_compare.py` | 对比脚本 |

## 7. 复现

```bash
# 训练（必须带 half_year 协议）
uv run --project . python -m scripts.research.walkforward_train \
    --fold F1 --seed 123 --train_protocol half_year \
    --out-root logs/walkforward_seed123

# 推理
uv run --project . python -m scripts.research.walkforward_eval \
    --fold F1 --run logs/walkforward_seed123/F1/run_s123/best_model.pth \
    --out-root logs/walkforward_seed123 --batch_size 1024

# 回测
uv run --project . python -m scripts.research.walkforward_eval \
    --fold F1 --backtest --preds logs/walkforward_seed123/F1/preds.npz \
    --out-root logs/walkforward_seed123

# 对比
uv run --project . python tmp/seed_compare.py --fold F1 \
    --base logs/walkforward_d0/F1/run_s42 --alt logs/walkforward_seed123/F1/run_s123
```
