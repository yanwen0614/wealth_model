# F6 身份与窗口一致性核查（2026-11-06）

回答一个问题：F6 的异常结果是否来自**身份错配**——即误加载了别的折的 checkpoint、
别的数据版本、错误的列序或错误的 horizon。这是 F6 归因的第一道门。

## 1. 结论

**身份完全一致，F6 的异常不是错配造成的。** 所有可核对的指纹均通过。

| 检查项 | 训练时记录 | 实际/当前 | 结果 |
|---|---|---|---|
| 折名 | `F6` | `F6` | ✅ |
| 训练窗 | 2023-04-01 ~ 2023-09-30 | 同（= train_end − 6 日历月） | ✅ |
| 验证窗 | 2023-10-01 ~ 2024-03-31 | 同 | ✅ |
| 测试声明窗 | 2024-04-01 ~ 2024-09-30 | 同 | ✅ |
| `train_protocol` | `half_year` | 同 | ✅ |
| seed / patience / epochs | 42 / 5 / 50 | 同 | ✅ |
| `early_stop_metric` | `rank_ic`（未降级） | 同 | ✅ |
| `predicted_horizon` | 10 | 10 | ✅ |
| `label_mode` | `excess` | 同 | ✅ |
| `normalize` | `relative` | 同 | ✅ |
| `seq_len` | 60 | 60 | ✅ |
| `featurenum` | 80 | 80（`stem.0.weight` shape `(128, 80, 7)`） | ✅ |
| parquet 大小 | 4,668,433,077 | 4,668,433,077 | ✅ |
| parquet 行数 | 12,404,539 | 12,404,539 | ✅ |
| parquet 路径 | `\\192.168.0.123\...\990e3d03e1f9.parquet` | `Z:/dev/.../990e3d03e1f9.parquet`（同一挂载） | ✅ |

## 2. 模型结构（从 checkpoint 权重反查）

| 项 | 实测 | 与配置 |
|---|---|---|
| 输入通道 | `stem.0.weight` = `(128, 80, 7)` | featurenum=80 ✅ |
| d_model | `out_proj.weight` = `(256, 256)` | 256 ✅ |
| transformer 层数 | layers 索引 0–3 | 4 层 ✅ |
| 输出类别 | `fc_cls.2.weight` = `(52, 256)` | num_classes=52 ✅ |
| 参数张量数 | 401 | — |
| checkpoint epoch | 0（0-indexed） | `best_epoch=1` ✅ |

## 3. 预测缓存身份

`preds_meta.json`：

| 项 | 值 |
|---|---|
| preds 路径 | `logs/walkforward_d0/F6/preds.npz` |
| checkpoint | `logs/walkforward_d0/F6/run_s42/best_model.pth` |
| fold | `F6` |
| label_mode | `excess` |
| predicted_horizon / verified_horizon | 10 / 10 |
| verified | `true` |

`preds.npz` 内容：

| 项 | 值 |
|---|---|
| 键 | `exp_ret`, `true_ret`, `dates`, `codes` |
| 样本数 | 562,461 |
| 日期范围 | 2024-04-01 ~ 2024-09-11 |
| 唯一日期数 | 112 |
| 唯一代码数 | 5042 |

与 `backtest.json` 的 `execution.calendar_days=112`、`execution.universe_codes=5042`
完全吻合。

## 4. 窗口边界核查（防越界 / 防串折）

| 检查 | 结果 |
|---|---|
| preds 是否越界（晚于 2024-09-30） | ❌ 否 |
| preds 是否早于 2024-04-01 | ❌ 否 |
| 是否混入 F7 训练窗日期（≥2024-10-01） | ❌ 否 |
| 声明窗交易日数 | 123 |
| preds 覆盖日数 | 112 |
| 缺口交易日数 | **11**（= horizon 10 + 1） |

缺口恰为 `horizon+1` 个交易日，与 A 股标签语义 `future_ret[t]=open[t+1+10]/open[t+1]-1`
一致，**不是部分股票缺失，是全局截断**。

## 5. 对 F6 归因的意义

**排除项**（可以不再怀疑）：

1. 不是误加载 F7 或其他折的 checkpoint（折名、窗口、模型结构、path 全部匹配）
2. 不是数据版本错配（parquet size/row_count/路径全同）
3. 不是列序或特征维数错误（featurenum=80 与权重 shape 一致）
4. 不是 horizon 错配（preds_meta 的 verified_horizon=10）
5. 不是 best checkpoint 选错 epoch 的元数据问题（ckpt epoch=0 ↔ best_epoch=1）

**仍需归因**（缩窄后）：

1. **半年训练协议**：F6 只用了 2023-04~09 的 6 个月训练，而验证窗 2023-10~2024-03
   正是 F7 的训练窗。样本量 539,868 vs expanding 协议下更大的训练集。
2. **窗口覆盖缺口**：见 `f6_window_gap_20261106.md`，缺口 +26.10% 策略未参与，
   贡献约 48pp 的超额差。
3. **执行路径差异**：raw+historical vs adjusted+static（A2 对照负责）。

## 6. 复现

```powershell
uv run --project . python -c "import json; r=json.load(open('logs/walkforward_d0/F6/run_s42/run_identity.json',encoding='utf-8')); print(r['train_protocol'], r['train_window'], r['parquet']['row_count'], r['featurenum'])"
uv run --project . python -c "import numpy as np,pandas as pd; z=np.load('logs/walkforward_d0/F6/preds.npz',allow_pickle=True); d=pd.to_datetime(np.asarray(z['dates'])).normalize(); print(len(z['exp_ret']), d.min(), d.max(), len(set(d)))"
uv run --project . python -c "import torch; sd=torch.load('logs/walkforward_d0/F6/run_s42/best_model.pth',map_location='cpu',weights_only=False)['model']; print(sd['multi_window_cnn.stem.0.weight'].shape, sd['fc_cls.2.weight'].shape)"
```

## 7. 边界

- 本核查只证明**身份一致**，不证明**模型有预测能力**，也不解释收益。
- **训练脚本未漂移**：`run_identity.json` 记录 `train_script_sha256=1fdc82b0…`，
  与当前 `scripts/research/walkforward_train.py` 逐位一致（已实测）。
  `git_head=502da84` 与当前 HEAD 不同，但 `walkforward_train.py` 的改动是
  `--train_protocol` 参数（D0 实验前提），已在训练时生效并记录协议。
- 当前 HEAD 相对 `502da84` 的其余改动为文档、新增研究脚本、`occupancy` 修复
  与对应测试；不改变 F6 的训练输入或推理路径。
