# `B4060_robust_v2` 日度前瞻影子推理与对账台账（2026-12-27）

> **唯一判定：晋级可合并**。只读日度影子推理入口已实现并通过 `2026-12-18` 重载自检：`q20→0% = 0.9684`、`q60→0% = 1.0`、`soft_floor_50 = 0.9842`，29 项封包 SHA-256 校验通过，`2026-12-18` 及以前仅作探索期基线自检，不作真前瞻 OOD 声明；真前瞻需等待 `2026-12-18` 之后的真实新行情按日度快照契约输入。

- **实现入口**：[shadow_infer_b4060_v2.py](../../scripts/research/shadow_infer_b4060_v2.py)（只读推理，不修改 `artifacts/baseline/b4060_robust_v2/`）
- **单元测试**：[test_shadow_infer_b4060_v2.py](../../tests/unit/research/test_shadow_infer_b4060_v2.py)（10 项，覆盖封包篡改拦截、`2026-12-18` 自检、幂等台账、冲突拦截、日度快照契约与新交易日 `gru` 影子不可用边界）
- **基线依据**：[b4060_robust_v2_baseline_20261227.md](b4060_robust_v2_baseline_20261227.md) · [验收标准](../agent/acceptance-b4060-robust-v2-parallel-20261227.md)

## 1. 当前输入/输出契约

- **封包一键校验**：读取 `artifacts/baseline/b4060_robust_v2/manifest.json`，核对关键字段（封包名、`cutoff_date`、`total_model_files=28`、策略参数、三个预设、分位键与单调性、未解除门禁、`smoke_check` 字段与种子/文件键对齐），并对 **29** 项文件（`10 exp_fix100` + `10 hy_fix60` + `5 cash_rank_r1_def_es` + `3 cash_radar_c_attn/*.pt` + `norm_stats.npz`）逐项计算 SHA-256；封包内多出或缺失文件均 fail closed。
- **选股口径**：`40% exp_fix100 + 60% hy_fix60` 各自 10 种子平均后做当日中心化排名并按 `0.40/0.60` 混合，再做一次当日中心化排名；合规过滤为 `cs_log_amt_20d >= 0.10`（20 日均成交额底 10%）且 `raw_vwap = exp(log_raw_price) >= 2.0` 元；输出前 10 合规候选及混合分数。
- **控仓雷达**：
  - 雷达 1：`5` 棵 `cash_rank_r1_def_es` 浅树按各折中位数填补缺失后预测并裁剪到 `[0,1]` 取均值，输出 `r1_pred_cash_rank`。
  - 雷达 2：`3` 个 `C_attn_lam050` 检查点 + `norm_stats.npz` 计算 `c_z_top100 = (cash_score - median(top100_stocks)) / (std(all_stocks) + 1e-12)`。
  - 融合：`cautious_min = min(exp_r1, exp_r2)`，输出 `q20_q90_f00`（`q20→0%`）、`q60_q90_f00`（`q60→0%`）与 `q20_q90_f50`（`soft_floor_50`）目标仓位及默认推荐仓位。
- **因果输入边界**：推理只读取目标交易日的 `X_f71/X_extra/X_pitfin` 行切片、`codes` 切片和 `tier2e_panel` 中 `date == 目标日` 的单行；不读取标签、未来特征或未来日期行。台账记录输入切片的 `x_day_sha256`、`codes_sha256`、`tier2e_row_sha256`、特征列数/列名哈希、`causal_input_scope` 与探索期/前瞻标记。
- **日度快照输入契约**（用于当前面板尚未覆盖的 `2026-12-18` 之后交易日；不存在则 fail closed，不虚构未来数据）：
  ```
  <daily_snapshot_root>/<YYYY-MM-DD>/X_day.npy      # float32 [n_stocks, 170]，列顺序与 reference feature_cols 完全一致
  <daily_snapshot_root>/<YYYY-MM-DD>/codes.npy      # unicode [n_stocks]，唯一代码
  <daily_snapshot_root>/<YYYY-MM-DD>/day_meta.json  # {"date","feature_cols":[170 列名],"tier2e":{46 个 P_style_idx 字段}, "sources":...}
  ```
  快照的 `feature_cols` 必须与参考面板 `meta.json` 的 `f71_cols + extra_cols + pit_cols` 完全一致，`tier2e` 必须包含全部 46 个 `P_style_idx` 特征；快照目录存在时优先于 `panel_cache`，字段缺失/日期不符/代码重复/形状不符均 fail closed。
- **影子对照 `gru_l60_2l_h64`**：仅记录、不改基线。`2026-12-18` 从 `logs/research_cache_20261227/cash_deep_gpu/preds.json` 的缓存折预测读取（优先 `OOD_1M`，同时保留 `F13_POST` 匹配项），记录 `pred=0.407243`、对应折分位和 `q20/q60/f50` 阴影仓位；缓存中未保存可执行 `.pt` 权重，因此 `2026-12-18` 之后的新交易日该影子项如实记为 `unavailable_for_new_date`（需要日度 60 日 `P_style_idx` 序列及已保存权重/重训），不影响基线推理。
- **台账**：输出 `logs/p1_shadow_20261227/ledger.jsonl`（按日一条确定性 JSON）与 `ledger.json`（按日期排序的汇总数组）。同一日期重复写入相同结果返回 `unchanged_idempotent` 不重复追加；同日期结果不同则 fail closed 拒绝覆盖。

## 2. `2026-12-18` 验收自检数字表

| 检查项 | 验收/基线参考 | 实测 | 状态 |
|---|---:|---:|---|
| 封包 SHA-256 文件数 | `29` | `29` | 通过 |
| 加载模型文件数 | `28` | `28` | 通过 |
| 交易股票数 `n_stocks` | `5,177` | `5,177` | 通过 |
| 合规股票数 `n_eligible` | `4,557` | `4,557` | 通过 |
| 前 10 合规候选 | `000726.SZ, 603518.SH, 603167.SH, 002722.SZ, 300172.SZ, 000906.SZ, 603808.SH, 603689.SH, 300230.SZ, 600526.SH` | 完全一致 | 通过 |
| 雷达 1 `r1_pred_cash_rank` | `0.48648` | `0.48648` | 通过 |
| 雷达 2 `r2_c_z_top100` | `-4.31254` | `-4.31254` | 通过 |
| `q20→0%`（`q20_q90_f00`） | `0.9684` | `0.9684` | 通过 |
| `q60→0%`（`q60_q90_f00`） | `1.0` | `1.0` | 通过 |
| `soft_floor_50`（`q20_q90_f50`） | `0.9842` | `0.9842` | 通过 |
| 影子 `gru_l60_2l_h64`（`OOD_1M` 缓存折） | 记录不改基线 | `pred=0.407243`，三档阴影仓位均为 `1.0` | 已挂载 |
| 台账幂等性（同参数重跑） | 不重复追加 | `unchanged_idempotent`，`ledger.jsonl` 保持 1 行 | 通过 |
| 缺失日期/缺字段 fail closed | 非零退出 | 已由单测覆盖 | 通过 |

## 3. 复现命令

```powershell
$py = "D:\code\cnn_full_20260905\cnn\.venv\Scripts\python.exe"
$env:PYTHONPATH = "D:\code\cnn_full_20260905\wt\p1-shadow;D:\code\cnn_full_20260905\cnn"

& $py -m scripts.research.shadow_infer_b4060_v2 --verify-bundle-only
& $py -m scripts.research.shadow_infer_b4060_v2 --date 2026-12-18 --out-dir logs/p1_shadow_20261227
& $py -m unittest tests.unit.research.test_shadow_infer_b4060_v2 -v
& $py -m compileall -q scripts/research/shadow_infer_b4060_v2.py tests/unit/research/test_shadow_infer_b4060_v2.py
& $py -m ruff check scripts/research/shadow_infer_b4060_v2.py tests/unit/research/test_shadow_infer_b4060_v2.py
```

- 首次 `2026-12-18` 推理与台账写入实测约 `33.9s`；单元测试 `10` 项约 `5.4s`；`compileall` 与 `ruff check` 均零告警。
- `logs/` 产物按仓库规则忽略，不提交大文件；可在本地按上述命令重建台账。

## 4. 紧凑结果 JSON（`2026-12-18` 台账摘要）

```json
{
  "date": "2026-12-18",
  "bundle": {
    "bundle_name": "B4060_robust_v2",
    "manifest_sha256": "120f17f023496686667c0a3c2103fdd5009b2dcd0e0b8eee9a03f613f5ede149",
    "sha256_files_verified": 29,
    "model_files_loaded": 28,
    "manifest_fields_ok": true
  },
  "data_identity": {
    "source": "panel_cache+tier2e_panel",
    "n_stocks": 5177,
    "n_eligible": 4557,
    "feature_cols_count": 170,
    "feature_cols_sha256": "6d5022af2826a9873fb37fbc0e9c3347744258cfe72464022ba937672aa8db4d",
    "x_day_sha256": "6189180be1800a5dba76850c747ad5b8c8fd399fab4fb70265f14a5cd0f57630",
    "codes_sha256": "9593f8e10ca25ad82eba5a20443d23d8eba862905598f8fd74601819705d7dbe",
    "tier2e_row_sha256": "fcb776e0cdc9a5c7e6a80c5fe0d4a688f3e2037c889256f72485c74f927ceae7",
    "post_manifest_cutoff_date": false,
    "exploratory_in_sample": true
  },
  "top10_codes": ["000726.SZ", "603518.SH", "603167.SH", "002722.SZ", "300172.SZ", "000906.SZ", "603808.SH", "603689.SH", "300230.SZ", "600526.SH"],
  "radar": {"r1_pred_cash_rank": 0.48648, "r2_c_z_top100": -4.31254},
  "presets": {
    "q20_q90_f00": {"r1_exp": 0.9684, "r2_exp": 1.0, "cautious_min_exp": 0.9684},
    "q60_q90_f00": {"r1_exp": 1.0, "r2_exp": 1.0, "cautious_min_exp": 1.0},
    "q20_q90_f50": {"r1_exp": 0.9842, "r2_exp": 1.0, "cautious_min_exp": 0.9842}
  },
  "target_exposure": {"q20_to_0pct": 0.9684, "q60_to_0pct": 1.0, "soft_floor_50": 0.9842, "default_recommended_exposure": 0.9684},
  "shadow_gru_l60_2l_h64": {
    "status": "available_cached_fold_prediction",
    "primary_fold": "OOD_1M",
    "pred": 0.407243,
    "exposures": {"q20_q90_f00": 1.0, "q60_q90_f00": 1.0, "q20_q90_f50": 1.0},
    "modifies_baseline": false
  },
  "self_check": {"passed": true}
}
```

## 5. 未解除门禁与诚实披露

1. **无 `2026-12-18` 之后真前瞻样本**：当前面板与缓存最晚到 `2026-12-18`，该日及以前均在探索期查看，台账标记 `exploratory_in_sample=true`、`post_manifest_cutoff_date=false`；没有把历史自检冒充实盘前瞻 OOD。
2. **日度快照契约尚未接入真实新数据**：`2026-12-18` 之后的真实输入需要按 §1 契约逐日提供；单测中的 `2026-12-21` 快照为合成夹具，仅验证契约与 fail-closed 行为。
3. **`gru_l60_2l_h64` 仅缓存折预测**：`2026-12-18` 的记录来自 `preds.json` 的 `OOD_1M`/`F13_POST` 缓存值，不是当日重新加载权重的实时推理；缓存未保存该 GRU 权重，新交易日状态为 `unavailable_for_new_date`。
4. **雷达 2 分位未解除门禁**：`causal_c_z_top100_quantiles` 仍取自非重叠测试折 `F1..F13_POST`（`1,505` 日），不属于训练期 OOF 分位（`c_attn_quantiles_from_oos_test_folds_not_train_oof`）。
5. **其他既有未解除门禁**：`st_verification="unverifiable"`、静态 `20%` 股息税压力口径、`#8` 稳定性未达 `0.50`、`F12` 的 `adjusted_fallback`。
