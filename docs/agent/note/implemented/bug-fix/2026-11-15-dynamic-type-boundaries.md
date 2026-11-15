# Agent Note: 动态研究入口的精确类型边界

Status: implemented — clean 4e有限工程验收通过；当前合流版本待限定验证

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

clean `4e7c811d0b69a505c263d4f567b30339527f5021` 获有限工程验收：动态93项、公共22项均0F/0E/0S，默认与显式双False对照通过；11项真实core及两项旧blob parity属于这些用例的子集。383项原始源码字节保持冻结身份；相同源码37文件的type 0E/0W、compile和ruff信用已独立核实，不冒称在新合流版本重跑。

[永久保全回执](/D:/code/cnn_evidence/clean_4e7c811_115_attempt0001_20261115/PRESERVATION.json) SHA256为 `af52afcf5d2c0372b3f5413cadc7616fc7d0e8f367647c96de1b1dee338e2b75`，453个payload共5,858,962字节。限定验收不覆盖normal70；其R5原范围结果仍属于原运行身份，不拼成当前全仓185项验收。原类型失败与dirty候选8F/10E的证据保留，不改写为通过。

当前合流保留4e的既有Python源码，同时纳入main真实选行模块。合流需要自己的源码身份和审批；clean Git正例依赖新HEAD，115项须在新clean身份下真实验证。已有静态信用只适用于其逐blob和原始字节一致的限定目标，不授予合流执行或账户权限。

策略经济参数、默认研究开关、JSON字段、旧SHA pins及旧30f执行证据归属保持原状态；不存在新账户授权。
