# artifacts/ — 主基线模型产物

- 存放受版本控制的当前主基线封包权重（与运行期临时目录 `logs/` 及模型源码目录 `models/` 分离）。
- `baseline/b4060_robust_v2/`：`B4060_robust_v2` 28 模型封包（`6.86 MB`，`manifest.json` 含 `29` 个权重/统计文件 SHA-256）。
  - `exp_fix100/`：10 个长周期 GPU 选股树（`.ubj`）。
  - `hy_fix60/`：10 个半年 GPU 选股树（`.ubj`）。
  - `cash_rank_r1_def_es/`：5 个雷达 1 控仓树（`.ubj`，净化 5 折 OOF 分位）。
  - `cash_radar_c_attn/`：3 个雷达 2 截面自注意力 `[CASH]` 节点权重（`.pt`）与 `norm_stats.npz`。
- 打包与自检入口：[train_final_b4060_robust_v2.py](../scripts/research/train_final_b4060_robust_v2.py)；指标与未解除门禁见[主基线总表](../docs/research/b4060_robust_v2_baseline_20261227.md)。
- `candidates/b4060_robust_v2_oof/`：雷达 2 `C_attn_lam050` 训练期扩窗 OOF 分位候选 manifest（对照未替换主基线，见 [p0_radar2_train_oof_20261227.md](../docs/research/p0_radar2_train_oof_20261227.md)）。
- `candidates/f1_rg_fs_v1/`：`F9+`（`2024+`）全市场 5,206 股最小列 L2 快照增强候选（85 维 `F1_no_chip_vp` `Ridge(alpha=5e4)` 权重 `rg_f1_no_chip_vp.npz` + `manifest.json`，冻结自由尺度滚动联合回归 `rg_fs_all_w30/w60`、`guard=11`、`w∈[0,0.35]`，待 `2026-12-18` 后真前瞻验真；不替换 `baseline/b4060_robust_v2/`）。打包入口：[pack_f1_rg_fs_v1.py](../scripts/research/pack_f1_rg_fs_v1.py)；报告见[归档报告](../docs/research/snap_f1_full_5206_20270101.md)。
