# Agent Note: QG只读验收的资源预算

Status: implemented — QG外部只读验证profile已封存实现；首次真实完整运行未执行，无CODE或runtime PASS声明

## Problem

动态研究输入独立验收的QG只读validator原profile为RSS cap 2GiB、启动Available 4GiB。启动门多次在未创建工作child、仅有少量样本时停止，没有科学或数据失败结论。
4GiB是先前运行profile的资源约束，不是用户业务目标或全局偏好规定的数值，也不是PIT、输入内容或收益判据。
需要为这一只读负载单独确定资源预算，避免以启动门停止代替数据验收，同时不降低原内容核查与退出证据要求。

本note只拥有QG只读validator的资源profile，不改变动态政策或其他工作负载的资源约束。

## Decision

仅对QG只读验收采用profile `qg_readonly_rss1g_headroom2g_v1`，两个只读验收步骤共用同一profile与最早截止点：

| 项目 | 约束 |
|---|---|
| 受监控RSS cap | 1GiB = 1,073,741,824 B |
| 启动Available门 | 3GiB = 3,221,225,472 B |
| 计划系统余量 | 2GiB = 2,147,483,648 B，仅为规划目标 |
| 总deadline | 最早4小时deadline，切换验收步骤不重新计时 |
| 启动观察 | 保留原120秒观察，然后执行一次fresh strict门，维持原3×5采样契约 |
| 运行监控 | 保留1秒监控、CPU锁及原失败处理 |
| 退出权威 | 保留持有child对象的真实wait/退出码，不由等待方补写成功 |
| 失败与重试 | 失败不自动放宽profile或自动retry；保留原显式重试规则与失败证据 |

该profile不适用于账户、训练、源复制或context生成，不把QG预算转成这些负载的授权。
动态源执行H仍为`30f6297ec26270107e9728579730051d6425e574`；策略、科学criteria、原expected SHA和输入身份契约不变，旧4GiB配置字节及失败证据保留。
资源门通过只能允许启动只读核验，不能代替真实payload PASS、最终READY、账户授权或经济结论。

### 技术依据与限制

技术评估同意的消息引用为 `msg_1dd243412001z33ysmbjE6iAtT`。
states只做stream hash、不解析大表；但JSON对象、canonical副本及Git子进程仍可能增加内存。
旧约41.6MB只来自前置约1.5秒采样，不能据此保证完整负载在1GiB内，也不能证明持续保有2GiB系统余量。
1秒监控的对象为owned worker tree RSS，不包含outer及supervisor，且可能漏掉瞬时峰值；它不是OS硬quota，不声称系统或进程有强制内存隔离。
监控超限或超时时如实中止并保存观测，系统余量风险如实记录；不把中止改写为科学失败或验收PASS，也不临时扩大预算继续。

### 已封存配置

证据根为 `D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/`，profile只在该外部QG只读验证器中实现，不改动态源H。
[ASSEMBLY_MANIFEST.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/ASSEMBLY_MANIFEST.json) SHA256为`bdfe63a7c7e0f8e85dc7e5da4d90811f0b114d8f8545e0e9985402b0e2ecf486`，状态为`FROZEN_FOR_QG_PROFILE_REVIEW_NOT_EXECUTION_AUTHORIZED`。
[QG请求](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/request.template.json) SHA256为`f047ecbb9aa74c1f2e5f194bccb0f6fc4c2fc80a197345079c8088910a5e99ba`；[metadata请求](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/metadata_request.template.json) SHA256为`fa68a75cd7f9b081c6e025e24124d9af674d0b9ac1396f2e42c924fcf5fd4f11`。
真实admission helper `bounded_admission.py` SHA256为`874ffc3dc36b54d26d02f0e228c311cc4fb722caa734b3f0efab7dcb819514d7`；runtime `owned_runtime.py` SHA256为`1187240504fd1c11b53b22dc89b32f637b9620ed19764e934e3cb58b23fba03b`。请求、实际常量、POLICY及header/owner/report记录使用一致的1GiB cap与3GiB启动门；metadata继承已记录的最早绝对deadline，不重置4小时总预算。

## Alternatives considered

- **继续原2GiB RSS/4GiB Available profile等待**：多次无工作child的停止没有推进实际payload核验；保留原记录，但不将其作为QG专用负载必须沿用的科学条件。
- **靠GC获得启动余量**：实测只释放约0.54MB，不能解释或解决系统数百MB量级的可用内存波动，不作为启动保证。
- **杀用户Apps、未知进程或清缓存**：不采用，不能为了只读验收改变其他工作负载或用户环境。

## Consequences

[PROFILE_TEST_OWNER.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/PROFILE_TEST_OWNER.json)记录19580持child29688、真实wait exit0，6项fake合同测试用时0.009秒。范围仅配置一致性与模拟边界，无真实系统观察、strict资源门、CPU锁或payload验证，不升级为CODE或runtime PASS。
[ASSEMBLY_VALIDATION.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/ASSEMBLY_VALIDATION.json)记录5个默认入口各真实exit0且NOT_EXECUTED，`payload_validation_executed=false`、`accounts_started=0`；这些退出只证明默认不执行及装配一致性。
当前TD仅核配置一致性；首次真实完整QG运行未执行，尚无实际资源门通过、真实payload PASS或最终READY结论。profile封存实现与运行授权、科学验收分别判断。
普通导航只链接配置的当前状态，预算选择理由由本note独占，不另建同一决策owner。
输入独立验收、正式税后、历史PIT、参数稳定性与干净OOS缺口不会因本资源profile改变而关闭。
