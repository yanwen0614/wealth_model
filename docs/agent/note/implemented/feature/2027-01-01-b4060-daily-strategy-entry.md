# Agent Note: B4060 每日策略推理入口下沉到 CNN 仓库

Status: implemented — `scripts/b4060_daily_strategy.py` 已落地并接入 quant-dev `quant-b4060` Flow

## Problem

特征计算与导出已收口到 quant-dev（`scripts/export_b4060_panel.py`），但每日消费导出特征
生成策略产出仍依赖一次性自检目录里的脚本（`quant-data/shared/cnn_selfcheck_20261218/`），
默认路径指向旧研究缓存（`tmp/new_data_20261226/panel_cache`、`logs/research_cache_*`），
无法作为稳定入口被每日调度调用，也没有落在 CNN 仓库版本管理中。

## Alternatives considered

| 备选 | 落败原因 |
|---|---|
| **继续使用 `quant-data/shared` 下的自检脚本** | 不在任何仓库版本控制内，路径硬编码到旧研究缓存；quant-dev Flow 无法以稳定契约调用 |
| **把推理逻辑落到 quant-dev** | 模型封包与 `CrossSectionalCashTransformer` 都在 CNN 仓库，复制/跨仓引用会让模型与推理漂移 |
| **在 CNN 仓库重写一套精简推理** | 已验证脚本包含 29 文件 SHA-256 校验、快照 fail-closed、幂等 ledger、2026-12-18 自检与雷达归一化等契约，重写只会引入行为差异 |
| **提升验证脚本并新增一条端到端入口（采纳）** | 保留已验证实现，仅把默认路径改为 quant-dev 导出根（`--env`/`--export-root`），补 CLI 路径解析、快照/面板等价、账本幂等与真封包合成推理测试 |

## Decision

1. `scripts/b4060_daily_strategy.py` 为 CNN 侧唯一每日策略推理入口；特征计算与导出仍
   只由 quant-dev 负责。
2. 默认读取 `<QUANT_DATA_ROOT or ~/code/quant-data>/<env>/train_data_b4060/`（`--env`
   缺省取 `QUANT_DB_ENV`，否则 `prd`）：优先 `daily/<YYYY-MM-DD>/` 快照，缺该日期时回退
   `panel/` + `p_style_idx.parquet`，显式 `--daily-snapshot-root` / `--panel-dir` /
   `--tier2e-panel` 仍可覆盖。
3. 默认账本目录为 `<cnn-repo>/logs/b4060_daily_strategy/`；输出结构沿用已验证的
   `p1_shadow_ledger_v1`（按日幂等、冲突 fail-closed），不在本次改动中重命名 schema。
4. 2026-12-18 `cutoff` 自检保留 fail-closed；历史数据修订会让该日自检 mismatch，但
   目标日 > cutoff（每日产出场景）不受影响。
