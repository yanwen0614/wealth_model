# Agent Note: `--thresholds` 未给 `--primary-threshold` 时的主档阈值回退

Status: implemented — 修复 `--thresholds` 端到端路径在 CLI 默认 `None` 下的 TypeError

## Problem

`_primary_target_combo`（`scripts/research/walkforward_eval.py`）在显式阈值模式下用
`int(primary_threshold)` 做最近阈值选取，而 CLI `--primary-threshold` 的默认值是
`None`。任何「传 `--thresholds` 但不传 `--primary-threshold`」的调用（v2 邻域回测的
常规用法）都会在网格开始前抛 `TypeError`。

`None` 默认不是笔误：`--summary` 需要区分「用户显式给了主阈值」与「从每折
`backtest.json` 记录的 `primary_threshold` 回读」，因此 CLI 层必须保留 `None` 作为
「未指定」哨兵。真正的缺口在回测路径缺少把哨兵归一化的地方。

## Alternatives considered

- **CLI 默认改 `default=600`**：最省事，但会抹掉 `--summary` 的「未指定」语义
  （`summarize` 依赖 `None` 才去回读产物字段），等于用一个机器的默认值污染另一个
  子命令的输入契约。放弃。
- **把回退逻辑只放在 `backtest_fold` 入口**：能修崩溃，但 `_primary_target_combo`
  作为独立函数仍有 `None` 崩溃面，测试也不好直接用 None 表达「CLI 未给出」。
  因此两处都兜底：入口归一化（对外契约），函数内部兜底（防御单点调用）。
- **回退到网格首个/最后一个阈值**：无预注册依据，等于自创主参数。放弃。

## Decision

新增模块常量 `DEFAULT_PRIMARY_THRESHOLD = 600`（= `PRIMARY_TARGET` 的 100 + 500，
预注册 §5.1 主参数阈值）。两处消费同一个常量：

1. `backtest_fold` 入口：`primary_threshold is None` → `DEFAULT_PRIMARY_THRESHOLD`，
   其余转 `int`；此后下游（`primary_target` 行选取、`payload["primary_threshold"]`）
   只见整型。
2. `_primary_target_combo`：`thresholds` 非空且入参为 `None` 时同样回退该常量，
   保证独立调用不崩。

CLI 默认仍为 `None`，`--summary` 语义不变。`thresholds is None`（18 点网格）路径
完全不读取该值，仍返回 `PRIMARY_TARGET`，逐位不变（已用真实 F1 产物对照 18 行
target + 5 行 rolling + `primary` 全等验证）。

## Consequences

- 显式阈值模式在未给主阈值时行为确定：选手册中阈值最接近 600 的点，平局取网格
  靠前者，与 `primary_target` 行选取同口径。
- 18 点网格与 D0/expanding 既有产物不受影响。
- `backtest_fold` 的 `primary_threshold` 类型放宽为 `int | None`，与 CLI 和
  `summarize` 保持一致。
- 该修复只覆盖主档选取；`--thresholds` 路径的其它端到端行为（例如没有 600 在内
  的阈值集合、rolling 网格仍是全量）不在本 note 范围。
