# Agent Note: F3账户实例的外部资源预算

Status: implemented — F3-only外部预算已实际执行并独立消费、金融产物审查PASS；经济FAIL，三格后停止新账户

## Problem

F1/F2完整producer的worker tree采样峰值分别为1,417,383,936 B与1,548,152,832 B，来源为[F1 owner](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F1/a0001/producer.owner.json)和[F2 owner](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/outer_wait_v3/cells/K3_F2/a0001/producer.owner.json)。
F3相对F2的states字节数约增1.78%、行数约增1.79%、codes约增5.37%；这些负载差异及采样不足以证明F3真实峰值，但可支持一个允许失败的单折外部预算。
资源启动失败不代表策略经济失败；需要区分外层调度门、producer内部门和实际账户结果。

## Decision

采用profile `f3_account_rss1920m_headroom2048m_v1`，仅用于显式授权的K3:F3外部账户实例；不适用于QG、训练、其他折或全30节点矩阵。
以已观察producer峰值最大值乘1.30，再向上取64MiB整数倍：`ceil(max(1417383936,1548152832)×1.30/67108864)×67108864 = 2013265920 B`。

| 项目 | 范围与数值 |
|---|---|
| 外部worker tree RSS采样cap | 1920MiB = 2,013,265,920 B |
| 计划系统余量 | 2048MiB = 2,147,483,648 B，仅为预算意图 |
| 外部Available启动门 | cap＋计划余量 = 3968MiB = 4,160,749,568 B |
| producer内部门 | 4096MiB = 4,294,967,296 B，3次、间隔0.05秒，原源码不改 |
| 外部观察与strict | 最多120秒观察，然后一次fresh strict 3×5秒 |
| 运行约束 | 1秒采样、最早4小时deadline、Popen前deadline检查、CPU锁、held-Popen真实wait及失败留证停止 |

外部3968MiB门不替代内部4096MiB门，不能将整个账户执行称为“3968MiB门”。外层通过但内层拒绝时可实际exit1、无账户回测，经济字段保持null，不判经济FAIL。
动态H保持`30f6297ec26270107e9728579730051d6425e574`；内部producer `dynamic_position_run.py` SHA256保持`05a797d6f88d803be48df283f1690d31cc1ae84bd22a466e975ad30477a4ee9c`。
策略、科学门、expected输入、plan及真实F2前驱不变。旧2GiB/4GiB配置与失败字节保留；[QG只读1GiB/3GiB决策](2026-11-15-qg-readonly-resource-budget.md)保持独立，不修改或合并其scope。

### 冻结证据与授权边界

技术评估消息为`msg_1dd781735001ZYV3A9IjjgYC5D`，有限配置PASS消息为`msg_1dd865a04001Tj9LsuBIzMfA6V`。
永久根为`D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4/`，见[RESOURCE_PROFILE.json](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4/RESOURCE_PROFILE.json)、[ASSEMBLY_MANIFEST.json](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4/ASSEMBLY_MANIFEST.json)及[配置审查](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4/reviews/td_configuration_review.json)。
该冻结profile SHA256为`02b5e89155b146c88295cd023fc07514d727f43d6971e2cc11c7bd862d08bcd0`，manifest SHA256为`b8eefe4bc67ccf914d620d2807e52796a021a76275332105b55ac49f89e554a3`。封存scope为`K3_F3_A0003_EXTERNAL_ONLY`，装配状态`ASSEMBLED_NOT_ACCOUNT_AUTHORIZED`保留原字节；同逻辑新实例仍须各自精确request/profile/source及账户授权绑定，不能以该配置审查自动获得执行或后27节点授权。

## Alternatives considered

- **原外部2GiB RSS/4GiB门继续不变**：已有完整F1/F2采样与F3规模比较，可为单折采用带余量的较窄预算；原记录保留，不把它的启动阈值当科学或永久用户约束。
- **仅依靠回收已结束自有闲置会话获得启动保证**：曾观测Available约增93MB，但系统波动不能作因果或持续余量证明，不能替代外部fresh strict及producer内部门；不杀用户Apps或未知进程，不以清缓存换取放行。

## Consequences

[VALIDATION_REPORT.json](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4/VALIDATION_REPORT.json)记录6项纯fake合同通过，持有者28932取得child14040真实wait0、wrapper0；真实资源门及账户启动均为0。有限配置PASS不是F3账户成功或经济结果。
1920MiB预算允许失败，不是峰值上界证明；采样可漏短峰、不是OS硬quota，计划2048MiB余量不保证持续可用。不得因低采样或临时空闲在失败后自动放宽或重试。
F3实际实例的独立[终态](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/execution/K3_F3_a0005/EXECUTION_TERMINAL.json) SHA256为`94024c2309a619027e7084f06979675d23a921cb27df31c3503cd57cff9b2d91`，精确绑定scope `ONLYF3_A0005`、request、profile、来源字典及真实F2前驱。producer、consumer及held outer均真实exit0；[receipt](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/cells/K3_F3/a0005/consumer_report.receipt.json) SHA256为`cfc3d8c13dfb96d91c44c2384ad685f2e76e5e019970b0bb1d6efbc205492577`。原冻结配置与旧启动失败不回写，失败attempt不计经济分母。

| 实测启动门 | Available采样 B | 实际阈值 B |
|---|---|---:|
| 外部producer strict | 4342026240 / 4398030848 / 4410880000 | 4160749568 |
| producer内部原门 | 4423376896 / 4425523200 / 4425355264 | 4294967296 |
| 外部consumer strict | 4455841792 / 4450250752 / 4398870528 | 4160749568 |

三组门均实际通过，内部4096MiB门未改或绕过。producer/consumer受监控树RSS采样峰值为1,544,704,000 B / 517,808,128 B，无采样violation；不含监控外对象、不保证瞬时峰值或持续2048MiB余量，也不是OS硬quota。
[新窗口身份](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/execution/K3_F3_a0005/NEW_WINDOW_IDENTITY.json)与[CLI记录](D:/code/cnn_evidence/dynamic_30f6297_prefix3_20261115/revisions/f3_account_budget_v4_a0005/execution/K3_F3_a0005/NEW_WINDOW_CLI_RESULT.json)确认复用原自有session `$936`，新增window `@2/F3_A0005`、旧`@1`保留、CLI0，未新建session或杀进程；不据此推断内存下降的因果效果。

金融产物审查为FINANCIAL_ARTIFACT_REVIEW PASS（`msg_1ddcfb326001ivBM353MiVl46I`），主窗仍亏损，经济FAIL；执行范围及口径见[三格结果](../../../../research/halfyear_four_arm_band10_results_20261114.md#动态k3前缀的当前结果)。三格1 PASS、2 FAIL后已停止全部新账户，后27节点未授权。此profile仅覆盖F3外部资源，不等于QG或其他格预算调整，也不把产物PASS升级为经济目标通过。
该资源决策不关闭源PIT、科学oracle独立性、正式税后、稳定性或干净OOS，也不改变固定四政策A/B6/10、C/D5/10的结果。
