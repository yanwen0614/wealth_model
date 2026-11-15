# Agent Note: 动态研究入口的精确类型边界

Status: implemented — d90有限工程验收通过，已合main；真实账户与研究边界保持

## Problem

动态研究入口用局部精确声明表达异构序列化结果、费用参数、Optional 值及测试夹具的类型边界。原诊断的同范围对照确认113条继承，一对截断诊断仍为UNRESOLVED；来源分类不能豁免类型失败，也不因当前检查通过而回写旧分类。

## Decision

- `SnapshotPayload` 描述 core 0.1.3 `AccountSnapshot` 的完整顶层序列化字段。泛型序列化算法、字段、数值和输出顺序保持原实现；窄 cast 仅描述这一已知 dataclass 的结果，不断言任意 JSON 为快照。
- 公司行动的两个窄 cast 分别依赖 `load_action_bundle(include_corporate_actions=True)` 构造 provider、`CorporateActionEvent.__post_init__` 拒绝缺失 `ex_date`；事件序列化结果仍由原 dataclass 分支产生字典。
- runner 的五个费用参数逐项读取 `UNIFIED_FEES`。元数据身份函数只扩展为既有费用 resolver 与策略 factory 两种 callable 的联合，不改变它们的调用契约。
- 已有拒绝条件使用等价显式分支以收窄 Optional；日期解析具有明确日期元组返回类型。factory 与测试夹具持有的可选状态保留其 None 初始值。
- 模块路径辅助函数对缺失 `__file__` 继续抛 `TypeError`，错误文本为 `module file path is required`；有效路径仍交给 `Path`。
- 测试行情替身保留原位置调用，并接受原方法的关键字名及 `interval` 参数。非空断言只用于这些测试明确需要行情或已构造策略的位置；`TinyMarket` 的缺行情路径仍返回 None。

## Alternatives considered

- 不采用通用 serializer 的大范围重写或重建快照字典，避免改变未消费字段、递归规则及产物字节。
- 不把费用来源改成另一份数值常量，不泛化 runner 公共策略返回为任意动态属性容器。
- 不缩小37文件类型范围，不使用批量忽略或 Any 规避错误；不将截断诊断记为确认继承。

## Consequences

缺失模块路径的异常文本和测试替身的关键字调用能力是明确的行为边界。轻量标准库反例覆盖这两点；这些反例不是正式类型或账户回归结果。

已合main的 `d90cf0da2941389c16b35eba14f064f9a4167a7f` 获有限工程验收：本次实际动态93项、公共22项均0F/0E/0S，默认与显式双False对照、Git新H正负例通过；11项真实core及两项旧blob parity属于这些用例的子集。403项源码原始字节保持封存身份。37文件type 0E/0W、compile与ruff为已核实的同raw静态信用；654选行55项为同源码组件信用，均未在本次重跑。

[永久保全回执](/D:/code/cnn_evidence/clean_d90cf0d_115_attempt0001_20261115/PRESERVATION.json) SHA256为 `2756aa857cd93ae5dccbe06d9c2099723e4d95608b825d0be6e8c8329bd2a6de`，487个payload共6,803,010字节。本次未重跑normal70；其R5原范围结果仍属于原运行身份，不拼成当前全仓计数。原类型失败、dirty候选8F/10E及4e原验收证据保留，不回写或改绑。

工程验收只绑定上述d90的源码、有限用例与组件信用，不替代30f真实输入/执行审批、历史源PIT或正式税务认证。文档状态更新不重绑运行H；新账户仍须自己的完整来源、计划与审批，不能以main合入或工程PASS自动放行。

策略经济参数、默认研究开关、JSON字段、旧SHA pins及旧30f执行证据归属保持原状态；不存在新账户授权。
