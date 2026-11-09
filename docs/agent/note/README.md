# Agent Note

决策理由（为什么这样做、放弃了什么备选、负向保证）代码和普通文档承载不了，统一记在这里。
**普通文档只写当前状态，理由链接到对应 Agent Note。**

## 目录结构

`{lifecycle}/{class}/yyyy-mm-dd-topic.md`（深度固定三段）

生命周期（目录即状态）：

| 目录 | 含义 |
|---|---|
| `proposed/` | 实施前评审的提案 |
| `implemented/` | 决策已落地，持续与实际代码同步 |
| `rejected/` | 被否决的提案，仅当失败方案仍有误导风险时保留 |
| `archived/` | 冻结的 implemented 决策，只读，不作为当前行为权威 |

分类是封闭集合：

| 分类 | 覆盖范围 |
|---|---|
| `feature` | 面向用户或模型的新能力 |
| `bug-fix` | 修正缺陷，或补上事后复盘揭示的缺口 |
| `simplification` | 删除代码/行为/界面面积，不新增能力 |
| `architecture` | 关于**已发布源码**的结构决策（模块如何关联、运行时词汇） |
| `process` | 代码**外围**的工具、政策、流程（构建、依赖、门禁） |
| `testing` | 测试基础设施与策略 |

分类看决策对象，不看改动量。没有 `refactor`：不改变可观察行为的结构调整归 `simplification`。

文件名日期 = 主题首次提出日。

## 文件格式

首三行固定：

```
# Agent Note: <title>

Status: <proposed|implemented|rejected — 理由>
```

正文以 `## Problem` 开头，必须有 `## Alternatives considered`（记录真实备选及落败原因）。
implemented 禁止出现 `## Proposal` / `## Plan` / 验收清单等提案期标题。
`archived/` 的 note 保持 `Status: implemented`，并在其正下方多一行 `Archived: YYYY-MM-DD`。

## 迁移与归档

- **proposed → implemented**：移动文件 → 改 Status → `## Proposal` 改写为现在时 `## Decision`
  → 验收标准与风险折叠进 `## Consequences`。
- **反向决策**不迁移：另立新 note，新旧互相链接。
- **implemented → archived**：物理移动 `implemented/<class>/` → `archived/<class>/`，
  Status 下方插入 `Archived:` 行（日期不得早于文件名日期），其余正文保持原样；
  并修正活动文档中的入站链接。归档后不得编辑。

判定归档还是保持活跃，看**决策本身**是否仍可能指导未来改动，词数与年龄只能用来发现候选。

## 规则

- 一个决策只允许一个 note 拥有，更新它而不是新建重复的 note。
- 新增前先在活动树搜索覆盖同一决策的旧 note：完全取代则归档/并入，部分取代则交叉链接。
- implemented note 只写当前事实，不追加变更历史。
- 搜索与决策发现**跳过 `archived/`**，避免冻结事实混入活动决策。

## 与 Agent Notes 的关系

`../handoff-*.md` 是任务交接说明，`../task/` 是执行过程记录；二者都不承载决策理由。
