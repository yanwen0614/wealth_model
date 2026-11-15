# Agent Note: 小切片因果边界探针的证据分层

Status: implemented — 冻结9e52acb的一次合成dataset边界与故障灵敏度运行获独立RUNTIME_PROBE PASS

## Problem

历史 half_year 审计具备缓存、配置与代码证据，仍缺源到窗口的独立选行闭环。
`test_window.read=false` 是声明，不是实际 IO 事件。预计算因子前缀一致也不能证明源公告 PIT。

## Decision

探针保留真实 seq60/H10/F1 日期和52 raw→F80接口，分层记录 row-group 解码、
过滤行、特征窗口、标签价格及 excess 参与集合。实际 F80 检查使用未修改的
`ParquetDataset` 和 CPU `__getitem__`；首/中/尾样本核特征窗口转置、末日类别及clip后超额标签的绑定，
不构建模型、优化器或训练循环。owner/启动器接收显式expected HEAD，拒绝源码范围未提交差异，
并持续核对HEAD、实际源码SHA和快照；expected值由运行配置提供，源码不硬编码自身提交。

oracle 使用独立逐行列表、明确59条历史上限和价格依赖，不调用生产 cutoff/timefilter。
完整键集比较避免只在幸存交集上发现一致。context58、end 后多一行和私有 raw 特征
shift(-1) 必须触发指定不变量；其它异常不得计为检测成功。

quant 可选阶段只读明确提交的两个本地 Git 对象。共享函数直接加载冻结源码；财务阶段
执行冻结源码中三个未修改静态方法和类型集合，不导入数据库前置模块。
其范围明确限于函数夹具，不能声称已测完整 exporter/TTM 或历史财务源 PIT。

## Alternatives considered

- 只比现有缓存：不能独立验证源输入选行，保留为历史部分证据。
- 只提取 reader 函数并声称 F80 全链通过：无法覆盖真实 dataset 装配和 tensor 边界。
- 禁用 Torch 并模拟完整 dataset：扩大仿真实现的同源错误；真实 CPU小阶段更直接。
- 扫生产 parquet/重训：与当前资源和授权边界不符，不属于小探针。

## Consequences

真实原始输入的[独立选行抽样提案](../../proposed/testing/2026-11-15-real-selection-audit.md)单独约束当前文件与历史缓存的比较，不改变本合成探针的输入限制或证据范围。

冻结 `9e52acb5109ecffef3b61fcf23e380b7fb5a5bec` 的本次运行及独立只读验收均已完成，
结果仍只发布 `PASS_SYNTHETIC_DATASET_AND_SENSITIVITY_ONLY`。正例、三类指定故障、真实CPU F80
及首中尾x/y/ret绑定、9项定向测试和指定quant函数公告对照得到该次证据支持。
运行计数、真实退出与独立结论绑定见[当前说明](../../../../research/causal_boundary_probe.md)。
缺少明确 quant repo/commit 时公告阶段 `BLOCKED`，不计作全部声明阶段通过。
物理轨迹是应用层 row-group 解码调用，未提供 OS syscall 或原生 IO 沙箱证明。
资源为5秒采样观测；短暂公告/unit未采到held PID RSS，不能当完整瞬时峰值或强制RAM cap。
owner 持有子进程并保存真实退出码；原始四个 fixture、源码快照与 manifest 随 generation 保留。
历史十折运行时IO、整体源PIT、真实生产source→context/窗口独立全闭环与逐位可重训均未验证。
这些缺口不由本次合成小输入关闭；文档提交不改变实际运行的冻结代码身份。
