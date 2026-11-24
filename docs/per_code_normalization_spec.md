# 归一化规范

当前默认数据及使用边界见[数据契约](../AGENTS.md#data-contract)。

**当前契约** · [输入维度](#输入维度) · [变换规则](#2-各组归一化决策逐组确认) · [实现映射](#5-实现映射) · [标签与回测边界](#52-标签和回测边界)

**历史记录** · [F53 实验配置](#f53-历史实验矩阵与适用范围) · [F53 实验结果](#7-f53-历史实验结果)。早期 G1–G9 表在 §2 的折叠区。

## 输入维度

| 配置 | 模型输入 | 组成 |
|---|---:|---|
| 当前 `train.py` 默认 | **80** | P18 + R16 + N12 + G6 + 1 共享 mask + 16 `cs_*` + 11 `mkt_*` |
| 仅关市场因子 `--no-mkt_factors` | 69 | 52 原始特征 + 1 共享 mask + 16 `cs_*` |
| 仅关截面排名 `--no-cs_rank` | 64 | 52 原始特征 + 1 共享 mask + 11 `mkt_*` |
| 两项都关 | 53 | 52 原始特征 + 1 共享 mask，旧 E0–E5 矩阵使用此配置 |

按折训练的 `--no-financial-features`（`scripts/research/walkforward_train.py`）是开发对照，须指定独立 `--out-root`。它排除 `gross_margin`、`net_margin`、`roe`、`roa`、`debt_to_equity` 及其中 4 个 `cs_*`，保留截面排名和市场因子，固定为 **F71 = 47 + 1 + 12 + 11**。上表关闭派生列的开关用于通用 `train.py`，不属于该按折入口的 F71 配置。自定义列组合以实际 `feature_cols_out` 为准。

列序为 `[P→R→N→G→mask→cs→mkt]`，最终维度以 `ParquetDataset.feature_cols_out` 为准。维度只表示列数。复用 checkpoint 要核对列名、顺序、变换和数据身份。Parquet 的 F60 命名描述导出因子集合。

| 旧记录中的维度 | 如何识别 |
|---|---|
| 69 | 旧 schema 为 51 原始列 + 18 逐列 mask。上表当前配置中的 69 列为 52 原始列 + 1 共享 mask + 16 截面排名。 |
| 53 | 旧 E0–E5 矩阵与上表双关配置在组成上均为 52 原始列 + 1 共享 mask。具体运行的变换、列序和数据身份仍按配置核对。 |
| 45 | 早期冻结 schema 的 39 原始列 + 6 mask。 |
| 55 | 历史实验维度，具体列清单以该次实验配置为准。 |

---

## 1. 总体剔除与保留

- **原始输入**按有序 52 列选择，再按配置附加派生列。P 组包含 `close`，用昨收作分母时，相对值表示日收益。
- **排除列**由 `PROHIBITED_COLUMNS` 定义，包括标识、时间、交易标记、原始收益 `return_*`、总股本、绝对成交量额、估值与成长列。历史 G2/G6/G7 分别是收益率、估值、成长分组。
- **双列表漂移保护**：既不在 whitelist 也不在 blacklist 的 parquet 列一律排除，并以 `warnings.warn` 显著列名提示维护者更新 whitelist/blacklist；whitelist 任一缺列直接报错。实验只能用显式 `feature_cols` 覆盖，且必须存在。

---

## 2. 各组归一化决策（逐组确认）

当前分组以 `data/schema.py` 的 `FEATURE_GROUPS` 为准。

| 新组 | 列数 | 列（顺序即输出列序契约） | 变换 | clip |
|---|---|---|---|---|
| **P 价格/量价** | 18 | `open,high,low,close,ma_5/10/20/60,ema_12/26,sar,trend_duokong,trend_shortline,macd,std_5/10/20,atr` | `x/close[t-1]-1`，按模式决定是否再做稳健标准化 | `±5` |
| **R 比值/波动** | 16 | `dmi,adx,boll,kelch,trend_duokong_dev,volatility_5/10/20,volume_ratio_5/10,gross_margin,net_margin,roe,roa,debt_to_equity,amihud` | `clip(asinh(x·scale),±5)`（`amihud scale=1e12`，其余 `scale=1.0`） | `±5` |
| **N 两融 rank** | 12 | 两融 rank 6 + `*_ts` 6 | 恒等 | `[0,1]` |
| **G 两融 raw** | 6 | 两融 `*_raw` 6 | 固定裁剪，`rolling` 的 `e5` 改用滚动限幅 | `G9_RAW_CLIP` |
| **mask** | 1 | `g9_observed_mask` | N12 + G6 中任一源值有限时为 1 | `{0,1}` |

标记名中的 G9 沿用早期两融分组名，当前检查的 18 个源值来自 N12 + G6。

G 组固定裁剪区间由 `data/scaler.py` 的 `G9_RAW_CLIP` 定义。rolling `e5` 中纳入滚动限幅的 G 列使用该模式的滚动规则。

| 原始列 | 固定裁剪区间 |
|---|---|
| `margin_net_buy_ratio_raw` | `[-1, 1]` |
| `margin_balance_chg_5d_raw` | `[-1, 5]` |
| `margin_buy_ratio_raw` | `[0, 1.5]` |
| `margin_balance_ratio_raw`、`short_balance_ratio_raw`、`short_sell_vol_ratio_raw` | `[0, 1]` |

> **R 组内 5 个财务列（`gross_margin, net_margin, roe, roa, debt_to_equity`）的 PIT 约束**：这些列的源头值必须逐版本 as-of
> （quant `financial_preprocessor.py` `_CONSOLIDATED_TYPES={1,5,27,28,36}` 保留重述版本链，`_asof_cum_matrix` 按
> 「公告日期 ≤ t」取值）。归一化无法消除源头泄漏。旧 8 月 F60 和当前默认 F60 均已发现财务前视。当前数据范围和重建状态见 [数据契约](../AGENTS.md#data-contract)及[验收导航](evidence_guide.md#数据交易费用与收益边界)。

<details>
<summary>附录 A · 早期 G1–G9 分组（39+6 schema）</summary>

2026-09-03 快照使用 `train_data_v1_20130101-20251231_0faaf8c69c89.parquet`（11.4M 行、5166 股、58 列）和 48 个原始导出因子。旧基线在 P 组使用静态 `per_code` 统计量。

当前 P18 包含旧 G1 的 12 列，另加 `close`、旧 G3 的 `std_5/10/20` 与 `atr`、旧 G5 的 `macd`。

| 组 | 成员（剔除后） | 缺失率 | 分布特征 | 变换 | Per-Code 操作 | 备注 |
|---|---|---|---|---|---|---|
| **G1 价格水平** 12 | `open/high/low, ma_5/10/20/60, ema_12/26, sar, trend_duokong/shortline` | `ma_60 2.73%, trend 11.47%`, 其余0~1% | `feature/prev_close -1` 后中心0，`open_rel std0.028`, `ma_60_rel std0.128` | `feature/prev_close -1`（prev_close 为同 code 上一日 close） | **per-code robust** `(x - median_code)/(IQR_code/1.349)` + `clip ±5` | 无非线性，已相对化不再 log/asinh；缺失填0 |
| **G2 收益率** 4 | `return_1d/5d/10d/20d` | — | — | — | **跳过，不入训** | 当前标签用未来收益 `open[t+1+horizon]/open[t+1]-1` 另算，horizon=10 |
| **G3 波动率** 7 | `volatility_5/10/20, std_5/10/20, atr` | 0.19~0.93% | 极右偏 `skew 11~131`, `p99/max` 55~725倍，正值下界0 | 无（已比值） | **仅 clip + per-code**：per-code 1/99 winsor clip，不做 log1p，不做 robust | 用户指定“仅clip” |
| **G4 量能** 3 | `volume_ratio_5/10, amihud` | 0.23~0.93% | `volume_ratio` 已是 `volume / shift(1).rolling(N).mean()` 比值，skew 188；`amihud = |ret|/(close*volume+1) rolling20.mean` 量级1e-12 | 无 | **仅 clip + per-code**，per-code 1/99 winsor | `volume/amount` 已剔除；比值已归一化不 log |
| **G5 技术** 6 | `macd, dmi, adx, boll, kelch, trend_duokong_dev` | `macd 1.5%, trend_dev 11.5%` | `macd = (EMA12-EMA26)-Signal9(hist)`，差值 `skew -85, 范围3874, p1 -4.4 p99 4.18`；其余5个已比值/有界 `dmi -31~37, adx 9~55, boll 0.03~0.70` | `macd` 做 `macd/prev_close -1`，其余无 | **macd: `relative + clip + per-code`**；其余5个 **跳过**（已归一化不处理） | `Signal9 = DIF的EMA9`，`DIF=EMA12-EMA26` |
| **G6 估值** 4 | `pe/pb/pcf/ps` | 6~10% | 动态 TTM 比值：`pe=市值/净利TTM, pb=市值/净资产, pcf=市值/经营现金流TTM, ps=市值/营收TTM`，双侧极端 `pe -217万~218万, pcf -210万~3054万` | `asinh` | **暂不入训，已剔除**（原 “仅 asinh + per-code”）|
| **G7 成长** 4 | `revenue_growth, profit_growth, *_qoq` | 4~15% | `YoY=(TTM-4季前TTM)/4季前TTM`, `QoQ=(单季-上季单季)/上季单季`，比值，极端因分母极小（几百万→几十亿，-1万→400万扭亏）`p99 2.3/16, max 2790/40867` | 无 | **暂不入训，已剔除**（原 “仅 clip + per-code”）|
| **G8 质量** 5 | `gross_margin, net_margin, roe, roa, debt_to_equity` | 1.4~9.8% | 比值 `gross 0.26±0.27, roe 0.06±10.6`，有界 | 无 | **跳过** | 已比值，缺失填0透传 |
| **G9 两融** 6 | `margin_* 6` | 53~56% | 已 `rank pct` 归一化 [0,1]，均匀 | 无 | **完全不做 per-code**，仅 `填0 + 单 mask + clip[0,1]兜底` | 存储前已截面 rank，缺失为非标的股全空 |

</details>

---

## 3. Per-Code 语义

- **相对昨收变换** `x / close[t-1] - 1` 是三种模式处理 P 组的共同起点。

| 模式 | P 组处理顺序 |
|---|---|
| `relative` | 相对昨收 → 裁剪 |
| `per_code` | 相对昨收 → 用本折训练统计量做稳健标准化 → 裁剪 |
| `rolling` | 入选列相对昨收 → 用截至当日的滚动统计量做稳健标准化 → 裁剪。其余 P 列只做相对昨收和裁剪。 |

- **IQR（四分位距）**：`Q3-Q1`，替代 `std`，同样抗极端；`IQR/1.349` 使尺度对齐正态 std（`IQR_TO_SIGMA=1.349`）。
- **robust**：`(x_rel - median) / (IQR/1.349 + EPS)` 后 `clip ±5`；仅 P 组使用（E0 无统计量，E1 静态，E2+ 滚动）。
- **asinh**：R 组 `clip(asinh(x·scale), ±5)`，保符号并压缩无界重尾（`amihud scale=1e12`，其余 1.0）。
- **clip / winsor**：N 组裁剪至 `[0,1]`。G 组按 `G9_RAW_CLIP` 固定裁剪，`rolling` 的 `e5` 使用滚动 1%/99% 分位限幅。

---

## 4. 缺失分级（per-code 内）

- **所有组**：仅对原始有效值计算/应用变换；变换完成后缺失或非有限输出为中性 `0`，不得先填原始 0 再 robust/winsor。
- **指标起始缺失**：指标历史不足产生的缺失在变换后填 0。
- **两融共享观测标记**：每个证券日检查填零前的 18 个源值（N12 + G6）。任一源值有限则 `g9_observed_mask=1`，18 个都缺失或非有限则为 `0`。因此 18 是输入检测列数，模型只追加一列标记。R 组不参与该检测。
- **源列缺失形态**：已有样本中，G 组 6 列分别和 N 组前 6 列共用底层序列，配对的有限值位置相同。合并这 6 对后，18 列剩下 12 个来源的观测序列。这是源数据的观察结果，输出仍是上述单列标记。
- **R 组缺失**：变换后缺失填 0。早期样本中 5 个财务列的非空率为 91.9~98.6%（`is_trading=True` 行）。非空率衡量字段覆盖，财务公告日的时点可得性需单独核验。

---

## 5. 实现映射

- **截面特征拼接**：`data.reader` 调用 [data.cs_mkt](../data/cs_mkt.py) 的 `append_cross_sectional_features`，填充非有限值后按 `cs_*`、`mkt_*` 的顺序附加到归一化结果。监督建窗与无标签窗口共用此路径。

- 配置：`data/dataset.py` `ParquetDataConfig.normalize` 默认 `"relative"`（`config/defaults.py` `_BASE_CONFIG` 的 `NORMALIZE="relative"`；另支持 `per_code`/`rolling`），`per_code_add_mask=True`；默认 `feature_cols` 为 `data/schema.py` 批准 **52 列** `APPROVED_RAW_FEATURES`（`default_feature_cols(normalize)`），输出末尾追加 1 个 `g9_observed_mask`。
- 规则注册：`data/scaler.py` `ColumnRule` dataclass + `COLUMN_RULES`（由 `data/schema.py` `FEATURE_GROUPS` 生成，共 52 列），`column_rule(col)` 与 `data/schema.py column_group(col)` 对未知列 raise；命名常量 `ASINH_CLIP=5.0`、`P_CLIP=(-5,5)`、`N_CLIP=(0,1)`、`AMIHUD_SCALE=1e12`、`RELATIVE_DENOMINATOR="close"`、`G9_RAW_CLIP`。
- Scaler 两实现：
  - `RelativeScaler(feature_cols, add_mask=True)`（E0）：**无 `fit`**，P `x/close[t-1]-1`（+`clip±5`）、R asinh、N clip01、G fixed_clip；缺失填 0，`feature_cols_out` 末尾 shared mask。
  - `PerCodeGroupedScaler`（E1）：按 `COLUMN_RULES` 路由，仅 **P 组** `fit(df)` 按 code 独立算 `median/IQR`（在 `x/close[t-1]-1` 相对值上），`transform_code(code, feat, cols, close)` 输出 `(v-med)/(IQR/1.349+EPS)` clip±5；R/N/G 走确定性规则；未见 code 回退 `global_stats`。
- 版本与持久化：`SCALER_VERSION="v4_per_code"`、`TRANSFORM_VERSION="per_code_transform_v4"`；`logs/scaler_per_code.pkl` 仅接受该 payload（旧 `v3_per_code` 拒绝），含 `feature_cols`/`feature_cols_out`/`mask_cols` 与 canonical JSON SHA-256 `identity_manifest/identity_hash`、`schema_manifest`。identity 绑定 resolved parquet path、size/mtime_ns、parquet row/schema digest、fit 日期、特征顺序、normalization/mask/filter/max_codes 和 transform digest。训练仅复用 identity 与 schema 完全一致的缓存，否则重拟合覆盖；旧/非法 payload 不会回退为原始 pickle。验证/评估始终接收内存中的训练 scaler，绝不 `fit`。
- **窗口历史补齐（context）**：每股从 `start_date` 前取至多 `max(seq_len-1,1)` 条交易行。非训练 rolling 的上限为 `max(seq_len-1,251)`。这些行可进入输入窗口，`valid_starts` 排除以它们为标签日的窗口。
- **历史补齐行的截面成员**：默认 `legacy_future_live_v1` 用起始日及之后有可用行的证券名单，筛选起始日前的历史行，因此早期截面可能随日后名单变化。`past_only_v1` 仅根据已有历史选取补齐行的成员，后续证券名单不参与筛选。按折训练可用 `--context-membership past_only_v1 --no_cache`，限 `relative`、`seq_len=60`，不能设置缓存目录或重建缓存。[成员实现](../data/reader.py) · [已知影响](implementation_issues.md#默认预热截面依赖起始日后的成员)
- **有效日期覆盖**：有标签模式要求窗口历史充足、实际未来收益可计算。以每股交易行为单位，样本尾部至少缺 `horizon+1` 个标签，历史不足、未来价格缺失与每股采样上限还会进一步减少窗口。完整日历无标签推理可保留数据尾部的完整输入窗口。
- **滚动统计量预热**：历史足够时，前 251 行加当日行构成 252 日滚动窗。有效观测不足 120 个时，该列使用本折训练期冻结的回退变换。
- 模型：默认 `featurenum=80`（52 raw feature + 1 shared mask + 16 cs + 11 mkt），由 `CNNTransformer` 使用；`featurenum` 以 `ParquetDataset.num_features=len(feature_cols_out)` 实测派生为权威，`train.py --featurenum` 缺省 None，显式≠实测 raise。
- **缓存契约**：`data/feature_cache.py` 的 memmap 缓存保存归一化后的 `features`（float32）与小数组。`v3_relative_groups` 是 `relative`、`per_code` 和 `rolling` 共用的格式标识。缓存键依照归一化身份、rolling scope、输出列、训练统计身份及窗口配置隔离。`per_code` 和 `rolling` 的验证侧仍必须使用本折训练侧的静态统计量。

### 5.1 Rolling 实验边界

- `--normalize` 选择变换方式。`--rolling_scope` 只在 `--normalize rolling` 时选择滚动列集，默认 `e5`。`rolling --rolling_scope e0` 的滚动列集为空。实验臂 E0 和 E1 由模式决定变换，传 `--rolling_scope` 对它们的特征变换无效。
- `data/rolling_scaler.py` `ROLLING_SCOPE_FEATURES`（由 `FEATURE_GROUPS` 派生）：`e0=∅`、`e1/e2=P 组 18 列`、`e3=P+volatility_5/10/20`、`e4=+volume_ratio_5/10+amihud`、`e5=+G9 *_raw 6`；滚动列数 0/18/18/21/24/30。
- 入 scope 的 **P 列**先 relative，再按 `[t-251,t]`（window=252、`min_periods=120`、含当日 t）做 rolling median/IQR robust 并 `clip±5`；入 scope 的 **vol/volume/G 列**做 rolling 1%/99% winsor；**非 scope 列**按 `COLUMN_RULES`（P relative+clip / R asinh / N clip01 / G fixed_clip）。
- `close` 属于 P 组，relative 分母为 `close[t-1]`。`ROLLING_VERSION="v2_rolling_scope_e0_e5"`、`ROLLING_TRANSFORM_VERSION="rolling_transform_v2"`、`_RollingDatasetState.PAYLOAD_VERSION="v2_rolling_state"`。启用标记且包含至少一个观测源列时，归一化结果追加 `g9_observed_mask`，包括 `e5` 下 G 组列参与滚动变换的情况。
- `relative`/`per_code` 与 `rolling` 的 mode、version、schema、state、transform digest 和 checkpoint identity 必须隔离，禁止互用。
- Quant 的导出脚本把行情和因子写成训练 Parquet。CNN 在读入 Parquet 后执行 rolling，用于支持该模式的训练和推理。Quant 导出步骤只提供原始输入列。

#### F53 历史实验矩阵与适用范围

原实验关闭截面排名和市场因子，实测 F53，seed 42、batch 1024、patience 5、lr 3e-4。F80 增加了 16 个截面排名和 11 个市场因子，可能改变模型学到的权重与预测。旧 IC、收益和模式排名须在 F80 上用匹配配置重验。当前默认 `relative` 使用无需拟合的实现。`e5` 的 30 指滚动变换列数。

| 历史实验臂 | `--normalize` | rolling 参数 `--rolling_scope` | 滚动列集（列数） | P 组统计量 |
|---|---|---|---|---|
| E0 | `relative` | 不适用 | 无 | 仅相对昨收变换与裁剪 |
| E1 | `per_code` | 不适用 | 无 | 每股 P 组在本折训练集拟合静态 robust 统计量 |
| E2 | `rolling` | `e2` | P（18） | 252 滚动 robust |
| E3 | `rolling` | `e3` | P + volatility_5/10/20（21） | 252 滚动 robust |
| E4 | `rolling` | `e4` | + volume_ratio_5/10 + amihud（24） | 252 滚动 robust |
| E5 | `rolling` | `e5` | + G9 `*_raw` 6（30） | 252 滚动 robust |

> `rolling` 下的 `e1` 和 `e2` 都滚动处理 P18。实验臂 E1 是 `per_code`，实验臂 E2 是 `rolling --rolling_scope e2`。两臂处理同一组 P 列，统计量分别来自本折训练期和逐日滚动窗。E2–E5 在同一 rolling 模式下逐步扩大 scope。

### 5.2 标签和回测边界

- 窗口长度 `T=60`，默认 horizon=10（`config/defaults.py` `_BASE_CONFIG` `HORIZON=10`）。
- 标签收益：`open[t+1+horizon]/open[t+1]-1`，51 个 BINS 边界对应 `C=52` 类。
- 回测在 T 日收盘决策、下一交易日开盘执行。H10 测量固定区间的个股收益，供训练和验证排序。`target` 按排名退出，实际持仓可短于或长于 10 个交易日。账户收益按实际成交、持仓估值及费用计算，因此即使预测排序改善，也需要独立验证账户收益。
- 通用 CLI 的 `UNIFIED_*` 是固定费率，v2 研究使用执行日历史费率。`--capital` 默认 100 万，旧 `--cost_rate` 已废弃。[费率表](evidence_guide.md#数据交易费用与收益边界)
- 回测基准：大盘指数 close-to-close（`--benchmark_index` 默认 `000300.SH`）；`--topn` 默认 `5 10 20`；target 默认 `sell_buffer=500` / 可选 `--exit-on-nonpositive`；输出 `avg_cash_ratio`。
- target 强买门槛：`--strong_buy_threshold F`（target 模式）为**绝对预测收益强买门槛**，仅当买入带（`rank <= target_size`）候选 `exp_ret >= F` 才买入；不满足者跳过该槽、**留现金、不补位**。默认 `0.0` = 关闭该规则（行为与不启用前逐位一致），负值由引擎 `raise ValueError`。与 `min_edge` 正交，执行顺序 `min_edge → strong_buy → 涨停检查`。
- 旧 close-close 标签和缓存仅作历史记录，不能与当前 open-open 数据、checkpoint 或回测结果混用。

---

## 6. 实验记录与待核事项

- [x] 早期 G1~G9 逐组讨论确认（**历史**）
- [x] redesign：实现 P/R/N/G 分组 + `ColumnRule` + 三策略（relative/per_code/rolling），`schema`/`scaler`/`rolling_scaler`/`dataset`/`train` 已落地
- [x] 小样本验证：`--max_codes 10 --normalize relative` 检查默认 `x [80,60]` 无 NaN/inf
- [ ] 全量冒烟：按 5.1 的 E0–E5 矩阵重训/评估（`--max_codes` 全量）

---

## 7. F53 历史实验结果

> 2026-09-15 的 E0–E5 回测，seed 42，样本为 2026-01 至 08，基准为沪深300。[配置与 F80 适用范围](#f53-历史实验矩阵与适用范围)

> 依据：Val Loss/Acc、截面 RankIC（`scripts/eval_bins_mapping.py`）、rolling 与 target 回测（新费用模型 + 指数基准）、`--strong_buy_threshold` 扫描（0/2%/3%/5% × b500/exitnp × size 5/10/50）。任务结论留档：`docs/agent/task/agent_task_conclusions.md`（§1 E0–E5 对照、§2 费用与退出、§3 强买门槛）。

| 臂 | RankIC | rolling 超额(top10) | target exitnp 超额 **均值**(s5/10/20/50) | 评价 |
|---|---|---|---|---|
| **E0 relative** | 0.0248 | -39.6 | **+23.5**（+25.6/+32.5/+22.0/+14.0） | 该次对照中唯一 exitnp 四档均为正 |
| E1 per_code | 0.0302 | -19.3 | +17.3（-7.4/+28.4/+16.8/+31.5） | 次选；**仅大组合 size≥50 更优**，s5 方差极大 |
| E2 rolling e2 | 0.0415 | -21.1 | -11.0 | 不稳定 |
| E3 rolling e3 | **0.0441** | **-13.8** | -13.7 | **信号质量最好**，但 IC 未转化为可交易超额 |
| E4 rolling e4 | 0.0339 | **-7.1** | -11.8 | 不稳定 |
| E5 rolling e5 | 0.0399 | -24.1 | -24.1 | 多引入 G9 raw 无增益 |

**F53 历史结论**：
1. 该次 F53 对照中，E0 的 `target --exit-on-nonpositive` 四档超额均为正。
2. E1 在对照的大组合（size≥50）中高于 E0，小组合波动较大。
3. E3 的 RankIC 最高，`target --exit-on-nonpositive` 的平均超额为负。
4. E2/E4 结果方向不一致，E5 在该对照中未显示增益。
5. `--strong_buy_threshold` 是「空仓/风险预算」开关（阈值↑ → 现金比与跳过数单调↑），**非选股 α**：2% 近乎无效（模型头部预测已 >2%），5% 时现金比 45–67%、样本骤减、方差极大。
6. **保留**：单 seed、单区间（154 日）、t 值弱；exitnp 含择时成分，需多 seed + 换手/行业暴露归因后才能定论。
