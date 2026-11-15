# Agent Note: QG只读验收的资源预算

Status: implemented — QG只读profile首次真实双阶段运行完成，限定输入技术验收PASS/READY；不构成科学或收益验收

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
[ASSEMBLY_MANIFEST.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/ASSEMBLY_MANIFEST.json) SHA256为`bdfe63a7c7e0f8e85dc7e5da4d90811f0b114d8f8545e0e9985402b0e2ecf486`；封存时状态`FROZEN_FOR_QG_PROFILE_REVIEW_NOT_EXECUTION_AUTHORIZED`保持原字节，实际授权及运行终态另见RUN_RESULT，不回写原seal。
[QG请求](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/request.template.json) SHA256为`f047ecbb9aa74c1f2e5f194bccb0f6fc4c2fc80a197345079c8088910a5e99ba`；[metadata请求](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/metadata_request.template.json) SHA256为`fa68a75cd7f9b081c6e025e24124d9af674d0b9ac1396f2e42c924fcf5fd4f11`。
真实admission helper `bounded_admission.py` SHA256为`874ffc3dc36b54d26d02f0e228c311cc4fb722caa734b3f0efab7dcb819514d7`；runtime `owned_runtime.py` SHA256为`1187240504fd1c11b53b22dc89b32f637b9620ed19764e934e3cb58b23fba03b`。请求、实际常量、POLICY及header/owner/report记录使用一致的1GiB cap与3GiB启动门；metadata继承已记录的最早绝对deadline，不重置4小时总预算。

## Alternatives considered

- **继续原2GiB RSS/4GiB Available profile等待**：多次无工作child的停止没有推进实际payload核验；保留原记录，但不将其作为QG专用负载必须沿用的科学条件。
- **靠GC获得启动余量**：实测只释放约0.54MB，不能解释或解决系统数百MB量级的可用内存波动，不作为启动保证。
- **杀用户Apps、未知进程或清缓存**：不采用，不能为了只读验收改变其他工作负载或用户环境。

## Consequences

[PROFILE_TEST_OWNER.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/PROFILE_TEST_OWNER.json)记录19580持child29688、真实wait exit0，6项fake合同测试用时0.009秒。该项仍仅证明配置一致性与模拟边界，不替代独立真实运行。
[ASSEMBLY_VALIDATION.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/ASSEMBLY_VALIDATION.json)记录5个默认入口各真实exit0且NOT_EXECUTED，`payload_validation_executed=false`、`accounts_started=0`；这些退出只证明默认不执行及装配一致性。

[RUN_RESULT.json](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/RUN_RESULT.json) SHA256为`262703bd62e08103968ef20b226b87e2f48e3fa8416a822a538d1a5e07b09a3e`，真实双阶段完成，最终为`READY_FOR_SEPARATELY_AUTHORIZED_ACCOUNT`。source/context阶段10折PASS，40文件共1,671,094,133 B实际stream hash，报告SHA256为`db1d29f6b608c788f6000249986c8976ecbed31787f5895cd353aaa3a5940a74`；[final metadata报告](D:/code/cnn_evidence/dynamic_input_qg_30f6297_20261115_v5/final_metadata_0005/REPORT.json) SHA256为`84d0955442ea637db24d5765fda8d709140c9c8d4a325ce804b0f0bd6d0cf023`，十折旧A均`MATCHED_SHARED_EXECUTION_CONTEXT`，50精确引用、changed_fields均为空。
两步worker及各层owner真实exit0，IO/resource violations均为空，CPU锁释放。沿用plan文件SHA `2c30e8fb84f1219144f9bd004c59672aca8acd515bc712ea0f3db337432bed9d`及canonical SHA `e771298d40ff2e5dbd6821b84369c79b381c7df78bf7079a3b0bda96f9d6a9c9`；输入验收报告记录30节点NOT_EXECUTED、账户启动0，READY本身不授予账户执行权限。
两步受监控worker tree的采样峰值分别为94,429,184 B与81,047,552 B；不含outer/supervisor、可漏短峰、非OS硬quota，2GiB余量仍仅为预算意图。本次成功不保证未来负载峰值或持续系统余量，也不将该profile扩展到账户或训练。
通过范围仅为此次独立输入技术验收；IO计数限成功study SHA/read调用，不是全部OS IO追踪，不声明本次fresh读取raw源、远端或checkpoint。完整源PIT、科学oracle独立性、正式税后及连续账户缺口未关闭，不提供动态政策收益或经济通过结论。真实账户须另行授权、执行和独立消费。
普通导航只链接配置的当前状态，预算选择理由由本note独占，不另建同一决策owner。
资源配置本身不构成输入验收，当前限定技术PASS由上述真实运行报告支持；正式税后、历史PIT、参数稳定性与干净OOS缺口仍未关闭。
