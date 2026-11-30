# Agent Note: F3 有界训练的显式 pretax 口径

Status: implemented — 私有 pretax 执行口径已落地，活动 attempt 和运行结果以独立授权、消费及实际回执为准

## Problem

股息税账恢复在已测 statutory 账户前缀中产生显著成本；显式 pretax 将学习实验与个人股息税账验证分开。
用户选择先完成有评分价值的学习实验，将真实持股期税账优化作为并行工作。
用户提供的税额约2768元/100万元和既有20%派息税压力情景未翻折的结论，属于这项选择的输入；这里不将其重新审计或推广为所有策略税负无关的规则。

## Decision

有界 F3 训练使用显式 pretax：个人股息所得税不计算，印花税、佣金、过户费和原滑点保留。
固定 F3、seed42、4057代码、A4+B4训练账户、每臂一次更新及合计最多四个实际优化步骤不变。
首账户1800秒、全程14400秒及原读量、内存、输出限额保留；val/test不包含在本次授权中。

私有 runner 直接调用 core 单账户入口。原 CA plan、CashTaxDelegation 来源与知识时钟校验、strict CorporateActionContext、原始开仓 SNAPSHOT 核验、数量/费用解析和逐更新 ExposureAudit 保留。
StatutoryTaxCashPolicy 仅提供初始声明身份，不安装为 core cash policy 或 observer；运行不进入税账推进和恢复。
coverage 声明保留来源 literal 值，并检查 policy/coverage 的身份与值一致；真实暴露的未知由原 strict delegation 拦截，不增加全域必须为 True 的前置条件。
actor 使用真实 core 的现金、冻结现金和账户快照，不使用静态初始税账代替实际持仓历史。

终局 receipt 从实际 core result 提取 NAV、cash、E-date 和持仓占用峰值。
税务状态为 `NOT_APPLIED_PRETAX_ASSUMPTION`，准备金和缺口为 `None`；空税务组表示未建立本轮税账，不表示税已清偿。
`formal_actual=false`，本轮也不声称测量了新的20%压力情景。

公共[statutory E1 runner](../feature/2026-11-18-real-e1-tax-runner.md)的税务接口和验收边界仍有效；该私有实验不替代真实税后执行。

## Alternatives considered

- 将 owner-ledger 优化验证和合入设为本轮共同前置：用户明确选择并行处理，避免税账工程阻塞学习实验。
- 仅修改模式标签而仍调用 statutory cash policy：不能消除恢复成本，也不能准确描述实际执行口径。
- 删除公司行动、关闭必要市场/现金/股份校验或降低费用：改变了执行问题，不属于该授权。
- 给 pretax NAV 事后附加税额并称为实际税后账户：没有在同一账户中执行相应现金流，不采用。

## Consequences

pretax 训练和真实持股期税务验证分别报告，最终真实税后目标、滚动稳定性及样本外边界不因此通过。
税账优化的组件结果与已消费的正式失败入口成本分别保留；它们既不充当本轮经济结果，也不自动增加账户或重试预算。
