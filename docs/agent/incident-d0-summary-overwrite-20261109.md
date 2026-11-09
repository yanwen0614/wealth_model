# D0 冻结产物事故记录（2026-11-09）

## 事故

2026-11-09 约 17:15，主会话在执行 D0 #8 回归验证时，误用

```
uv run --project . python -m scripts.research.walkforward_eval --summary --fold-set d0 \
    --out-root logs/walkforward_d0_fullcalendar_bt
```

直接写入冻结产物目录，**覆盖了 `logs/walkforward_d0_fullcalendar_bt/summary.json`**。

`logs/` 在 `.gitignore` 内，该文件无版本控制备份。

## 哈希链（全部实测）

| 阶段 | SHA256 | 字节数 | 来源 |
|---|---|---:|---|
| **原始（事故前）** | `05DCB321CA7B9CB45BE53E51CF8F5BE4203A9B7BC2287FEB05B3A9B5889AC7C2` | 19,642 | 事故前实测记录 |
| 覆盖后 | `60B21B44BD048ECCE53D80D3F43EA153C3646F5E0D8477C195AB4C4D8BD260D1` | — | 新代码（含 `fold_set`/`min_pass_folds`/`c8_method` 等字段） |
| 第 1 次恢复 | `05261F23323A17BC360D083686D6D58CDBEBF2397E3914CE8AEA1F493F3E4FBC` | — | 用 `tmp/d0_summary_check/summary.json` |
| 第 2 次恢复 | `7F8331510DC8E8EDE99E6FAD7911596BE11E327BD45D51222E0539B68FB858F1` | — | 用当前代码重算的原始结构 |
| **第 3 次恢复（当前）** | `DC5082A69826830FE1CE4F2E61C282EA546368EA74AC78211D5BBE548837F781` | **19,642** | 用 **32052bf 原始源码**在 8 折 `backtest.json` 副本上重算，再按原写入方式替换 `out_root` |

## 恢复方法与证据

1. `git show HEAD:scripts/research/walkforward_eval.py` 取出 32052bf 原始 `summarize()` 实现。
2. 该实现产出的 `summary` 顶层键为 **7 个**（`out_root` / `missing_folds` / `folds_present` / `diagnostic_folds_excluded` / `execution_gate` / `per_fold` / `criteria`），**无** `fold_set` / `min_pass_folds` / `max_negative_excess_folds` / `c8_method`。
3. 在 `tmp/d0_orig_reconstruct/` 用 8 折 `backtest.json` 副本重算，得到原始结构。
4. 按原代码的 `write_text(json.dumps(..., indent=2), encoding="utf-8")` 方式写回，仅将 `out_root` 从临时路径替换为 `logs\walkforward_d0_fullcalendar_bt`（用字节级 `replace` 保持 CRLF 与转义形式）。
5. 结果字节数 **19,642**，与事故前一致；顶层键 7 个，与原始一致。

## 语义核验（当前文件 vs 原始源码重算）

| 项 | 值 | 一致 |
|---|---|---|
| `criteria.target.c4_pass_folds` | 5 | ✅ |
| `criteria.target.c4_ok` | false | ✅ |
| `criteria.target.c5_negative_excess_folds` | 2 | ✅ |
| `criteria.target.c6_mean_excess_drop_best` | 0.041189930211508644 | ✅ |
| `criteria.target.c7_neighborhood_all_same_sign` | false | ✅ |
| `criteria.target.c8_spearman_mean` | 0.391640866873065 | ✅ |
| `criteria.target.c8_ok` | false | ✅ |
| `criteria.target.c9_plateau_range_max` | 0.24263424738307704 | ✅ |
| `criteria.rolling.*` | 全部 | ✅ |
| 顶层键集合 | 7 个，无新增字段 | ✅ |

除 `out_root`（路径字符串）外，与 32052bf 原始源码重算结果**逐键相同**。

## 未恢复项（如实声明）

**原始字节哈希 `05DCB321…` 未恢复。** 当前 `DC5082A6…` 与原始不同，尽管字节数相同（19,642）、结构相同（7 键）、语义相同。

可能原因（未逐一证实）：原文件可能由更早版本的 `summarize()` 生成（例如字段顺序或浮点 repr 的细微差异），而 32052bf 的代码已无法完全复现其字节形式。

**因此：不能说「原始证据已完全恢复」。** 准确表述是：**原字节暂未恢复；判据值（5/8、#8=0.391641、#9=0.24263 等）语义复核一致，结构与字节数一致。**

## 防复发措施（已落地）

1. `scripts/research/run_fingerprint.py` 新增 `FROZEN_PATH_PREFIXES`（`logs/walkforward_d0*`、`logs/KEEP`）、`FrozenPathWriteError`、`assert_writable()`。
2. `walkforward_eval.summarize()` 写盘前调用 `assert_writable()`；CLI 新增 `--allow-frozen-write`（默认 False），置位时向 stderr 警告。
3. `v2_pipeline._assert_not_d0` 改为复用同一份前缀清单（消除双清单）。
4. 实测：`assert_writable('logs/walkforward_d0_fullcalendar_bt/summary.json')` → `FrozenPathWriteError`。
5. 测试 `tests/unit/scripts/test_frozen_write_guard.py` 14 项覆盖前缀边界（含 `walkforward_d0x` 不误伤）。

## 保留物

- `tmp/d0_orig_reconstruct/summary.json`：原始源码重算输出（`out_root` 为临时路径）。
- `tmp/d0_orig_reconstruct/F1..F8/backtest.json`：8 折输入副本。
- `tmp/d0_loo_replay/`、`tmp/d0_summary_check/`：中间恢复尝试（**非原始备份**，含新代码字段）。
- `tmp/eval_orig_32052bf.py`：32052bf 的 `walkforward_eval.py` 原文。

## 不影响项

- D0 全部判据结论不变：**未通过**（`c4=5/8`、`#7=False`、`#8=False`、`#9=False`）。
- D0 的 8 折 `backtest.json`、`preds.npz`、训练 checkpoint 均未被触碰。
- v2 训练与产物不受影响。
