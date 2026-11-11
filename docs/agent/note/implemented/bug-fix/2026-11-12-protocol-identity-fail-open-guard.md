# Agent Note: 训练协议身份原语的两处 fail-open 收口

Status: implemented — 两个纯内存构造的反例已修复并加单测；真实产物零行为漂移

## Problem

`scripts/research/protocol_identity.py` 是训练协议身份（`expanding` / `half_year`）的
fail-closed 原语集合，被训练、推理、回测、连续账户、汇总五个入口调用。已固化的规则是
「不得仅凭目录名或缺失字段兜底」，但实测存在两个反例：

1. **显式 `train_protocol` 直接采信**：`identity_protocol` 在「显式协议」分支只把
   `fold.train_start/train_end` 拿去反推协议并比对，**不检查顶层 `train_window`**。
   把真实 half_year `run_identity.json` 的 `train_window` 改成 expanding 起点
   （`2015-07-01~2020-03-31`）后，仍返回 `half_year`、evidence 仍是「显式 train_protocol」。
   下游若按 `train_window` 解释训练规模，就会把 375,645 样本的产物当成 3,286,831 样本的产物。
2. **目录名兜底过宽**：`is_known_historical_expanding_path` 对任意祖先目录名
   `startswith("walkforward")` 且不含 half_year 标识即返回 `True`。空 payload +
   `logs/walkforward_unknown_custom/F1/backtest.json` 就能被判成 `expanding`，
   等于「新建一个目录名」即可放行空身份。

## Decision

1. **三字段交叉一致性校验**：当同一 payload 同时给出 `fold`（对象）、`train_window`
   与显式 `train_protocol` 时，`train_window.start/end` 必须等于
   `fold.train_start/train_end`，否则 raise，并在信息中指名哪个字段与哪个矛盾。
   只在三个字段都实际存在时校验，缺失时保持原有「显式协议优先」路径。
   内嵌 `train_identity` 块同样适用（scope 前缀为 `train_identity.`）。
2. **把目录名兜底收紧为白名单**：新增常量 `LEGACY_EXPANDING_ROOTS`，只登记枚举过、
   真实存在且需要兜底的历史 expanding 根目录名（精确匹配、小写）。`walkforward*`
   前缀本身不再构成凭据；不在白名单或任一祖先带 half_year 标识 → `False`，调用方走
   raise 分支。`legacy_expanding_root=True` 的布尔断言也不再单独生效，必须复核 case
   路径确实落在白名单根上。
3. **不改 `_protocol_from_fold_window` 的窗口要求**：它继续只看
   `train_start`/`train_end`。真实 `backtest.json` 层的 `fold` 可能不含完整 val/test，
   要求完整三窗会误杀既有产物（已用真实产物验证过这一点）。

## Alternatives considered

- **把 `_protocol_from_fold_window` 改成要求 val/test 完整**：能顺带堵住「只伪造训练窗」
  的变体，但真实 `walkforward_d0*/F*/backtest.json`、`seed_robust/*` 的 `fold` 并不保证
  val/test 全字段，会造成既有历史产物解析失败。放弃。
- **用正则匹配 `walkforward_(v2|d0|seed123|...)*` 前缀而非显式常量**：新目录名仍可能
  意外命中，且无法一眼核对「哪些根被信任」。放弃。
- **保留 `startswith("walkforward")` 但要求产物至少有一个身份字段**：那等于把
  「目录名兜底」换成「字段存在性检查」，反而改变了既有历史产物的通过条件（部分旧
  `preds_meta.json` 只有 `fold` 字符串、没有任何协议字段）。放弃。
- **在 `resolve_artifact_identity` 层加白名单而非 `is_known_historical_expanding_path`**：
  五个入口都直接调用后者做二次判定，改在底层才能一次覆盖全部调用面。

## Consequences

- 两个反例修复后均 raise；真实 F1 half_year payload（三字段自洽）仍判 `half_year`。
- 真实产物回归（`D:\code\cnn_full_20260905\cnn` 下三种 glob —— `logs/**/backtest.json` /
  `logs/**/preds_meta.json` / `logs/**/run_identity.json`，去重后 **166** 项）：修复前后
  **逐文件、逐请求方向行为完全一致**。
  - 路径溯源（`resolve_artifact_identity`）：修复前 166 项中 **8 项 raise**，修复后
    **同为 8 项 raise 且是同一批文件**；协议判定两侧均为 `expanding` 139 /
    `half_year` 19 / raise 8，逐文件零差异。
  - 双向请求（`expanding` 与 `half_year` 各跑一遍）：`expanding` 通过 139 / 拒绝 27，
    `half_year` 通过 19 / 拒绝 147，修复前后逐文件零差异（worktree cwd 实测）。
  - 这 8 项**本来就没有任何协议字段**（`train_protocol` 缺失、`fold` 是字符串
    `'F5'`/`'F8'` 或 None、无 `train_window`、无 `train_identity`），因此 fail-closed
    raise 是正确行为，不是误杀：
    - `logs/seed_robust/eval_s123/F5/preds_meta.json`
    - `logs/seed_robust/eval_s123/F8/preds_meta.json`
    - `logs/seed_robust/eval_s2024/F5/preds_meta.json`
    - `logs/seed_robust/eval_s2024/F8/preds_meta.json`
    - `logs/seed_robust/eval_s42/F5/preds_meta.json`
    - `logs/seed_robust/eval_s42/F8/preds_meta.json`
    - `logs/seed_robust_lr/eval_s42/F5/F5/preds_meta.json`
    - `logs/relative/run_20261026_100509/run_identity.json`
  - 入口函数层（`assert_preds_meta_protocol` 会追 `checkpoint` 上的 `run_identity.json`）
    存在 cwd 敏感项，与本次改动无关且修复前后同样一致：历史的
    `seed_robust*`/`walkforward_d0*`/`walkforward_seed123*` 的 `preds_meta` 只带相对
    `checkpoint`。从 worktree cwd 跑时那些相对路径不存在：7 个 `seed_robust*` 追不到
    身份被拒，19 个 D0/seed123 由「白名单 expanding 根」兜底通过。从主仓库 cwd 跑时
    能追到真实 `run_identity.json`（D0/seed123 记的是 `half_year`，与 expanding 请求
    冲突被拒），7 个 `seed_robust*` 因此通过。合计 26 个文件判定不同（净差
    `expanding` −12 / `half_year` +19），两种 cwd 下修复前与修复后逐文件零差异。
  - 结论：**没有任何真实产物被新校验误杀**，也没有原本被拒的产物变通过。
  - **边界（cwd 差异 = 已知溯源局限，不是本次改动引入）**：上述 26 个历史
    `preds_meta.json` 的实际协议解析结果会随 cwd 变化（worktree cwd 下 D0/seed123 由
    白名单兜底判 `expanding`，主仓库 cwd 下能追到真实 `run_identity.json` 判 `half_year`
    并因冲突被拒）。因此这里的「修复前后零漂移」只证明**该次改动未引入行为变化**，
    **不等于**「全部接口已一般性 fail-closed 正确」——cwd 敏感本身就是尚未收口的溯源局限。
    真实的 half_year 新身份块（同时含显式 `train_protocol` 与 `train_identity`）不依赖相对
    `checkpoint` 路径，不受该 cwd 例证影响。
- 白名单是**人工登记的封闭集合**：新增历史 expanding 根目录时需同步登记，否则该根下的
  无身份产物会被 fail-closed 拒绝。这是有意为之——宁可在新目录上手动确认，也不要
  让目录名自动获得信任。
- `walkforward_d0` / `walkforward_seed123` 的折级 `backtest.json` 记的是 expanding 折窗，
  其 `run_identity.json` 另记 `half_year`（D0 已知预注册偏离）。白名单只服务于前者这类
  无身份字段的历史产物；两者的实际协议仍以 `run_identity.json` 为准。
