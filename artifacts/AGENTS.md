# artifacts/ — 主基线模型产物

- 存放受版本控制的当前主基线封包权重（与运行期临时目录 `logs/` 及模型源码目录 `models/` 分离）。
- `baseline/b4060_robust_v2/`：`B4060_robust_v2` 28 模型封包（`6.86 MB`，`manifest.json` 含 `29` 个权重/统计文件 SHA-256）。
  - `exp_fix100/`：10 个长周期 GPU 选股树（`.ubj`）。
  - `hy_fix60/`：10 个半年 GPU 选股树（`.ubj`）。
  - `cash_rank_r1_def_es/`：5 个雷达 1 控仓树（`.ubj`，净化 5 折 OOF 分位）。
  - `cash_radar_c_attn/`：3 个雷达 2 截面自注意力 `[CASH]` 节点权重（`.pt`）与 `norm_stats.npz`。
- 打包与自检入口：[train_final_b4060_robust_v2.py](../scripts/research/train_final_b4060_robust_v2.py)；指标与未解除门禁见[主基线总表](../docs/research/b4060_robust_v2_baseline_20261227.md)。
