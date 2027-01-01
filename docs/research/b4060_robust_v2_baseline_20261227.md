# `B4060_robust_v2` 主基线模型与本地权重索引

> 本文只描述当前代码与封包模型的现状、对应研究报告及权重目录（主基线位于独立目录 `artifacts/baseline/`，运行缓存位于 `logs/`）。正式验收门禁见 §4。

- **打包脚本**：[train_final_b4060_robust_v2.py](../../scripts/research/train_final_b4060_robust_v2.py)
- **主基线产物**：`artifacts/baseline/b4060_robust_v2/`（`30` 文件、`6.86 MB`，`manifest.json` 含 `29` 个权重/统计文件 SHA-256 校验，已入库）

---

## 1. 当前主基线模型结构（28 个权重）

| 组件目录 | 文件数 / 体积 | 模型与配置 | 数据边界与校验值 |
|---|---|---|---|
| `exp_fix100/` | `10` `.ubj` / `3.69 MB` | GPU XGBoost 固定 `100` 轮，`depth=5/6` 交替，`mcw=150, reg_lambda=30, lr=0.04` | `11,011,498` 行（`2015-07-01..2026-12-03`, `guard=11`），SHA-256 已校验 |
| `hy_fix60/` | `10` `.ubj` / `2.21 MB` | GPU XGBoost 固定 `60` 轮，`depth=5/6` 交替，`mcw=150, reg_lambda=30, lr=0.03, colsample=0.6` | `548,833` 行（`2026-07-01..2026-12-03`, `guard=11`），SHA-256 已校验 |
| `cash_rank_r1_def_es/` | `5` `.ubj` / `0.26 MB` | 雷达 1（`xgb_d2_def_es`）：`P_style_idx` 46 列，`max_depth=2`，默认正则，`lr=0.05`，5 折净化 CV 早停（`n_est<=250, es=25`） | `2,777` 日（`2015-07-01..2026-12-03`），`best_it=[9, 28, 12, 7, 122]`，`oof_rmse=0.2316`，净化 OOF 分位 `q20=0.4839 / q60=0.5241 / q90=0.5655` |
| `cash_radar_c_attn/` | `3` `.pt` + `norm_stats.npz` / `0.67 MB` | 雷达 2（`C_attn_lam050`）：PyTorch 截面自注意力 `[CASH]` 节点（`d=64, nhead=4, L=1`，对称排序 + `0.5*0.25*BCE`），`seeds=[42,123,2024]` | `tr=2,663d / va=114d`，`best_ep=[1, 2, 1]`，`val_ic=[0.192, 0.216, 0.201]`；`c_z_top100` 历史分位（`1,505d` 非重叠测试折）：`q20=-3.510 / q60=-1.020 / q90=1.071` |
| `manifest.json` | `1` / `17.7 KB` | 默认规则 `cautious_min`（`min(exp_r1, exp_r2)`），默认档 `q20→q90→0%`；内置 `balanced`（`q60→q90→0%`）与 `soft_floor_50`（`q20→q90→50%`）预设 | 全 `29` 文件 SHA-256 核验通过 |

### `2026-12-18` 重载推理自检

- 在交易股票 `5,177` 只 → 流动性过滤（20 日均成交额底 `10%`、`raw_vwap >= 2.0 元`）后 `4,557` 只。
- 雷达 1：`pred_cash_rank = 0.48648` → `q20→0%` 建议 `0.9684`，`q60→0%` 建议 `1.0`。
- 雷达 2：`r2_c_z_top100 = -4.31254` → 建议 `1.0`。
- 默认 `cautious_min @ q20→q90→0%` 推荐仓位 `0.9684`（`balanced @ q60→0%` 为 `1.0`，`soft_floor_50` 为 `0.9842`）。

### 回测表现摘要（详见 [双雷达融合报告](dual_radar_fusion_20261227.md)）

- `cautious_min @ q20→q90→0%`（默认档，`w40_t1000`）：中位回撤 `3.8%`、`F7` 峰值回撤 `21.0%`（当折 `+18.9%`）、`F12` 峰值回撤 `16.9%`、`F13_POST +9.9%`（4 格均值 `+11.0%`）、最惨单折 `−0.14%`（4 格最惨 `−6.2%`），`F8` 峰值收益 `+37.3%`（`w50_t1200` `+61.8%`），`OOD_1M +14.0%`；4 格均 `7.50/10`、`+27.2%`、`MDD 3.7%`、`均仓 34.5%`。
- `cautious_min @ q60→q90→0%`（均衡档，均仓 `59.2%`）：4 格均 `8.00/10`（`9/9/7/7`, `pe=9.00`）、`+23.5%`、`MDD 8.7%`、`F13_POST +5.1%`（4 格全正），`F7` 峰值回撤约 `37%`。
- 12 格均值（全 `stale=0`）：`7.58/10`（`F2..F10` 为 `7.17/9`）、`MDD 6.9%`、`F7 +10.4%`、`F13_POST +3.3%`、`OOD_1M +13.6%`。

---

## 2. 关联研究脚本与报告

| 主题 | 脚本 | 报告 |
|---|---|---|
| 5,215 股 170 维 PIT 建模与回测 | `walkforward_b4060_pit.py` | [walkforward_b4060_pit_5215_20261226.md](walkforward_b4060_pit_5215_20261226.md) |
| 超参稳健性与排序校验 | `hparam_validate_b4060.py` | [hparam_validation_b4060_20261226.md](hparam_validation_b4060_20261226.md) |
| 仓位控制与外生源择时评估 | `eval_cash_policy_b4060.py` / `eval_cash_policy_tier2e.py` | [cash_policy_evaluation_b4060_20261226.md](cash_policy_evaluation_b4060_20261226.md) |
| 10 种子固定树数与软控仓底线 | `walkforward_b4060_robust.py` / `eval_robust_soft_floor.py` / `train_final_b4060_robust.py` | [b4060_robust_upgrade_20261226.md](b4060_robust_upgrade_20261226.md) |
| 控仓 GPU 深树与时序网络对照 | `eval_cash_deep_gpu.py` | [cash_deep_gpu_20261227.md](cash_deep_gpu_20261227.md) |
| 现金 `[CASH]` 联合排序对照 | `eval_cash_joint_rank.py` | [cash_joint_rank_20261227.md](cash_joint_rank_20261227.md) |
| 双雷达无前视融合评估 | `eval_dual_radar_fusion.py` | [dual_radar_fusion_20261227.md](dual_radar_fusion_20261227.md) |

---

## 3. 权重与紧凑产物清点（仅 `artifacts/baseline/` 与 `logs/KEEP/baseline/` 入库）

| 路径 | 体积 / 权重数 | 状态 | 用途 |
|---|---:|---|---|
| `artifacts/baseline/b4060_robust_v2/` | `6.86 MB` / `28` 模型 | 当前主基线（已入库） | `B4060_robust_v2` 封包（20 选股树 + 5 雷达 1 树 + 3 雷达 2 `.pt` + `norm_stats.npz` + `manifest.json`） |
| `artifacts/candidates/f1_rg_fs_v1/` | `<0.1 MB` / `1` 模型 | `F9+` 冻结候选（配套叠加，不覆盖主基线） | 85 维 `F1_no_chip_vp` `Ridge(alpha=5e4)` + 自由尺度滚动联合回归 `rg_fs_all_w30/w60`（`w∈[0,0.35], guard=11`）；[归档报告](snap_f1_full_5206_20270101.md) · [打包脚本](../../scripts/research/pack_f1_rg_fs_v1.py) |
| `logs/final_model_b4060_robust_20261226/` | `6.18 MB` / `25` 模型 | 归档对照 | 单控仓树（`xgb5`）封包 |
| `logs/research_cache_20261227/` | `64.56 MB` / `0` 权重 | 研究缓存 | GPU 控仓模型预测/统计、`C_attn_lam050` 与 `B4_custom_pw_cash_co` 14 折预测及汇总 JSON |
| `logs/research_cache_20261226/` | `8.46 MB` / `0` 权重 | 研究缓存 | `tier2e_panel.parquet`、`tier2e_preds.json` 及超参/空仓汇总 |
| `logs/dual_radar_fusion_20261227/` | `2.44 MB` / `0` 权重 | 研究缓存 | 双雷达因果信号与 14 折回测结果 |
| `logs/b4060_robust_20261226/` | `1,788.74 MB` / `0` 权重 | 研究缓存 | 10 种子原始预测、`fold_index/`、`soft_floor_ladder.json`、`c3_ledger/` |
| `logs/KEEP/` | `394.33 MB` / `28` 权重 | 受保护归档 | 历史 CNN 保留权重 |
| `logs/walkforward_v2/` & `walkforward_v2_halfyear/` | `430–435 MB` / 各 `10` 权重 | 历史对照 | 截至 `2026-09-30` 的 v2 CNN 基线权重 |
| `logs/walkforward/` & `walkforward_d0/` | `587–591 MB` / 各 `8` 权重 | 历史对照 | 早期 D0 CNN 八折权重 |

---

## 4. 未解除门禁与当前局限

1. `st_verification="unverifiable"`（`history_status` 为稀疏异常事件表，缺乏全量封闭 ST 名册）。
2. 完整持股期差别化股息税账本尚未补全（当前为静态 `20%` 现金股息预扣压力口径）。
3. `#8` 稳定性未达 `0.50`；`F12` 因原始行情库 `open=0.0` 异常走 `adjusted_fallback`。
4. 尚无 `2026-12-18` 之后未参与选参的真前瞻行情。
5. 雷达 2 当前 `causal_c_z_top100_quantiles` 取自非重叠测试折 `F1..F13_POST`（`1,505d`），不属于训练期 OOF 分位。
