# docs/ — 归一化决策留档

- 分组变更先更新 `per_code_normalization_spec.md` 的 P/R/N/G 表，并与 `data/schema.py`、`data/scaler.py` 和 `data/rolling_scaler.py` 同步。早期 G1–G9 表折叠保存，供查旧配置。
- [文档索引](README.md)按当前计划、运行指南和历史证据定位入口。新增文档在对应栏目登记。
- **人/Agent 双轨约定**：`README.md` 面向人类，仅放在更高级主目录（如根、`docs/`）；各代码与文档目录同级至少保留 `AGENTS.md` 供 AI agent 阅读（如 `docs/research/AGENTS.md`、`scripts/research/AGENTS.md`、`scripts/research/archive_202611_xgb_blend/AGENTS.md`）。既有被广泛引用的历史 `README.md` 与只读归档保留原路径避免断链。
- **仅描述当前状态**：活跃文档与注释只描述当前代码和项目现状，不得记录 AI 历史修改记录、临时阶段规划（如 phase1–phase5）或已作废的旧决策；尚未确认的实现偏差不得写成新的业务规则。
- [当前实验计划](research/NEXT_EXPERIMENT_PLAN.md#当前优先级学习型仓位动作规划)记录学习型仓位动作及正式验收前置条件。v2 十折使用 `scripts/research/walkforward_folds_v2.py`，编排与复现参数见[研究脚本](../scripts/research/README.md)。D0 八折入口按[历史协议](evidence_guide.md#折集训练窗与策略)解释。
- `img/` 产物图不入库。首次运行见[根 AGENTS.md](../AGENTS.md#首次检出)，`README_TRAINING_CHAIN.md` 是历史交付快照。
