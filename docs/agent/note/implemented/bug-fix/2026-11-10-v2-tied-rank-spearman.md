# Agent Note: v2 #8 改用平均秩 Spearman

Status: implemented — 已落地并通过单测与现成产物重算

## Problem

v2 判据 #8（参数取值两窗口排名一致性）原先直接复用 `data.labels.rank_ic` 做秩相关。
该函数用序位秩：

```python
xr = np.argsort(np.argsort(x)).astype(np.float64)
```

`argsort` 不处理并列，同值会被拆成互不相同的名次，且拆法依赖枚举顺序。实测反例：

```
a = [1, 1, 2], b = [1, 2, 3]
rank_ic(a, b)                   = 1.0
rank_ic(a[[1,0,2]], b[[1,0,2]]) = 0.5     ← 仅置换枚举顺序就变
scipy.stats.spearmanr(a, b)     = 0.8660254（置换后不变）
```

v2 #8 的输入恰好是并列密集的场景：7 个阈值点的 distinct 值数在真实十折上为
F1=3、F2=2、F3=4、F4=2、F5=4、F6=3、F7=2、F8=1、F9=6、F10=2。也就是说
#8 的逐折数值在很大程度上由「并列怎么拆」决定，而不是由参数优劣决定。
F8 七点完全同值，Spearman 本就未定义。

`rank_ic` 同时被训练早停与 D0 冻结口径使用，D0 的 `c8_spearman_mean=0.391641`
是冻结证据，不能为了修正 v2 而改变它。

## Decision

v2 路径专用平均秩 Spearman，D0 与 `data/labels.py` 不动。

- 新增 `scripts/research/walkforward_eval.py` `_average_rank`（并列取平均名次，
  名次从 1 起，等价 `scipy.stats.rankdata(method="average")`）与
  `_spearman_average_rank`（平均秩后算 Pearson；常数为 `NaN`）。
- `_leave_one_out_spearman` 增加 `average_rank: bool = True` 开关：
  v2 判据走平均秩，D0 的 `c8_loo_diagnostic` 显式传 `average_rank=False`
  保持序位秩，使 D0 全部数值与冻结产物逐位一致。
- `c8_method` 在 v2 记为 `leave_one_out_average_rank`；D0 仍为
  `cross_fold_mean_inclusive`，`_cross_fold_mean_inclusive_spearman` 未改动。
- **正式均值的唯一条件是十折齐备且全部有定义**（`c8_n_folds_used == 10` 且
  `undefined_folds` 为空）。条件不满足时 `c8_spearman_mean=null`，有效折均值
  单列到 `c8_spearman_mean_valid_folds` 并标 `c8_spearman_mean_is_diagnostic=true`。
  两种不齐原因分别披露：`c8_undefined_folds`（常数窗口，`status="undefined"`）与
  `c8_missing_folds`（缺产物，`status="fail"`）；两者 `c8_ok` 均为 `false`。
  不用 0 填充缺折/未定义折，也不用 9 折均值冒充十折均值。
- 打印抽成 `_print_c8`：v2 的 `c8_spearman_mean=None` 时打印 `undefined`
  而非 `f"{None:+.6f}"`（原写法会 `TypeError`），并逐项列出未定义折/缺产物折；
  D0 分支保持原输出。

## Alternatives considered

- **改 `data/labels.py` 的 `rank_ic` 为平均秩**：被否决。该函数是训练早停的
  既有口径，同时 D0 冻结值 0.391641 直接依赖其序位秩语义；改动会让冻结证据与代码
  不同源，且无法用「重算等于原值」自证。
- **直接依赖 `scipy.stats.spearmanr`**：被否决。`scipy` 在 `pyproject.toml` 里属
  `compute` 可选组，主链不保证安装；且 `spearmanr` 常数输入的返回值（NaN）
  与 `nan_policy` 行为需要额外包装，自己实现十行更可控、可单测。
- **F8 未定义时用 0 填充以凑满十折**：被否决。0 会被读成「无相关」，而常数窗口的
  相关性是无定义；填充会让 `c8_spearman_mean` 变成一个虚假的数值。
- **用 9 折均值直接作为 `c8_spearman_mean`**：被否决。预注册 §5.2.1 明确分母固定
  为 10 折且不得静默缩小；9 折均值只作诊断另列。
- **只在 `undefined_folds` 非空时置 `mean=None`**：被否决。缺产物（只有 9 折落盘）
  时 `undefined_folds` 为空，旧写法会把 9 折均值当正式值并标成非诊断，与
  「正式十折均值要求 10 折齐备」自相矛盾。现按 `c8_n_folds_used == required` 且
  无未定义折统一判定，缺折原因另立 `c8_missing_folds`。
- **保留 `c8_method="leave_one_out"` 不改名**：被否决。秩口径变了却沿用同名会让
  新旧产物无法区分，下游读 summary 时无法判断是否含并列修正。

## Consequences

- **这是一次看过 test 产物之后的口径澄清，不是赛前预注册**。预注册
  `docs/research/walkforward_prereg_v2_20261109.md` §5.2 只写「排名」，未定义并列处理；
  本 note 明确「排名 = 平均秩」。该澄清只能收窄、不能放宽判据，且修正后 #8 仍不通过
  （9 折诊断均值 −0.238252，F8 依旧未定义），因此不改变任何已宣布的结论方向，
  也不新增「通过」的可能。预注册文件本身未改动（其修订记录要求「未查看 v2 test 结果」）。
- v2 #8 逐折值整体改变（F1 −0.250000 → −0.578638 … F10 −0.392857 → −0.612372），
  9 折诊断均值由 −0.111111 变为 −0.238252；F8 依旧未定义，`c8_ok` 仍为 `False`，
  结论方向不变。
- 原 `logs/walkforward_v2_neighborhood/summary.json` 保持字节不变（sha256
  `b110d9db…`）；修正版写在新文件 `summary_tiedrank.json`。
- D0 冻结值 0.391641 未受影响，由 `tests/unit/scripts/test_v2_tied_rank.py`
  `TestSummaryD0Unaffected` 与对 `logs/walkforward_d0_fullcalendar_bt` 的临时
  out-root 重算双向断言。
- 平均秩语义由 `tests/unit/scripts/test_v2_tied_rank.py` 覆盖：反例 0.8660254、
  置换不变性、常数 → NaN、无并列时与 `rank_ic` 一致、真实 F1/F2 网格与 F8 常数窗口。
- 正式均值的齐备条件同样由该文件覆盖四种组合：缺产物折（`status="fail"`）、
  十折齐备全有限（正例）、十折齐备含常数折（`status="undefined"`）、D0 分支
  （数值均值、`is_diagnostic=false`）。
