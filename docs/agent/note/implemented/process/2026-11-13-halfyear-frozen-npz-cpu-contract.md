# Agent Note: half_year 固定预测缓存的 CPU 回放资源契约

Status: implemented — halfyear driver 强制 CPU frozen-NPZ 契约；源执行 6dbdf52 的 F1/band10 真实 A/A_deg 退化门已 PASS，锁内消费验证限本次空 WAL

## Problem

固定预测缓存的两臂账户回放不需要模型推理，但 GPU 空进程列表不能准确表达其资源需求。
失败证据 `tmp/halfyear_gate1/f1_gate1_exec_78ce645_20261113_062629_f93ce989/resource.json`
记录了有效内存最小值 4.779396 GiB、无竞争 Python 入口和 17 条 GPU 查询记录，随后资源门拒绝。
这些记录包含桌面程序及受限名称；它们既不证明存在训练，也不证明 GPU 空闲。

源码边界：`scripts/run_backtest.load_preds` 使用 `np.load(..., allow_pickle=False)`；
`backtest/cnn_adapter/runner.run_cnn_backtest` 把数组交给预测适配器并运行 core 的逐日账户循环。
checkpoint 在新 driver 中仅被流式哈希，没有传入模型加载器。
`walkforward_eval` 导入 `scripts.eval_bins_mapping`，后者经 `config.defaults` 调用
`torch.cuda.is_available()`；这是设备探测，不能表述为完全不触及 CUDA 相关 API。
模型加载和 forward 位于 `eval_bins_mapping.evaluate` 内，不属于固定 NPZ 回放调用链。

## Decision

本契约仅属于 `scripts/research/halfyear_gate1_run.py`。它固定声明并落盘
`execution_backend=cpu`、`prediction_source=frozen_npz`、`model_inference=false`，没有 GPU 或 skip 开关。
旧入口的资源规则由 [旧 gate1 资源 note](2026-11-11-gate1-resource-gate.md) 说明，保持适用。

- launcher 在创建 Python child 前设置 `CUDA_VISIBLE_DEVICES=-1`，完成后恢复自身环境。
  driver 在 execute 的资源采样及 context 导入前进入 `CpuReplayGuard`；helper 的模块导入只依赖标准库。
- guard 在导入 torch 前隐藏设备，拒绝已初始化 CUDA；安装初始化、迁移、默认 CUDA device/type、
  模型构造/加载/调用及 forward 的阻断。隐藏后的 `is_available()` 返回 False 并单独计数。
- 支持的 PyTorch Python 路径包括 `cuda.init/_lazy_init`、暴露的 `_C._cuda_init`、
  Tensor/Module `.cuda/.to(cuda)`、经 lazy init 的 CUDA factory，及 Module 的普通/直接 forward。
  现有及 guard 内声明的 Module 类都受保护；`torch.load`、`torch.jit.load`、`load_state_dict`，
  以及加载后可见的 `training.checkpoint.load_model_state` 和 `eval_bins_mapping.evaluate` 被阻断。
- 每次违规都有 sticky 记录；即使下游捕获异常，资源阶段检查、臂间检查及退出 guard 都不能给 PASS。
  patch 被替换、环境隔离状态改变或 guard 无法建立也失败；所有 patch/env 在 finally 中恢复。
- 放行只依强制 CPU 契约、原有连续三次有效内存采样（间隔 5 秒、最小值至少 4 GiB），
  以及可读取的 Python 进程信息中无竞争入口。内存或命令行未知仍拒绝。
- GPU 查询仅诊断：保留原始 stdout/stderr、returncode、异常、格式状态、PID/名称及名称权限标记。
  字节输出同时保留完整 hex 和用于展示的 UTF-8 解码文本，超时的部分输出同样保留。
  非空或未知都不转换为 GPU idle，`idle_assessment=NOT_ASSESSED` 不参与放行。

`plan.json`、`resource.json`、`cpu_contract.json`、`verdict.json` 承载声明与实际 guard 证据。
dry-run 不加载执行工作集、不建立执行 guard，仍只给 `DRY_RUN_VALIDATED`。

## Alternatives considered

- 保留 GPU 空列表：它是旧入口的保守流程规则，不是冻结 NPZ 账户循环的计算必要条件。
- 按 explorer/浏览器名称过滤或把权限不足当空闲：进程名称不能证明任务内容，未知也不是空闲。
- 任意 skip/GPU 开关：会绕过 CPU 契约或保留的内存、进程未知规则，不能表达固定执行边界。
- 仅设置环境变量：不足以处理已初始化 CUDA、CPU 模型推理或被捕获的违规尝试。
- 执行后比较显存：事后差值不能证明没有初始化、迁移、计算或模型调用。
- 改旧 gate、全局 config 或 runner：会改变其他训练/回放入口的政策，本契约不拥有这些入口。

## Consequences

CPU 回放仍可能争用 CPU、内存和 IO；启动前采样不是持续调度锁，专用时段由主会话安排。
源码/依赖身份、输入内容锁、F1/band10、A/A_deg 逐日逐笔证据门和 pretax 语义继续有效。
契约本身不等于账户等价证明；源执行 `6dbdf52` 的 F1/band10 真实 A/A_deg 回放已通过独立证据验收，
完整结果与归档见 [F1 结果报告](../../../../research/halfyear_gate1_f1_20261113.md)。
该 PASS 不覆盖 band100、其他臂/折，也不完成正式税后资金预算或盈利验收。
原失败 generation 保持失败记录，不能以新政策倒写其退出码或 verdict。

guard 是受信冻结调用链上的 Python API 约束，不是任意代码的 CUDA/模型沙箱：
不保证拦截刻意缓存的原函数、直接 native/ctypes CUDA 调用、自定义扩展或绕开这些入口的任意推理代码。
实际受支持路径由 mini/mock 违规、恢复、设备探测和 tiny NPZ 两臂接线测试覆盖。
状态 DB consumer 使用不含 URI 元字符的绝对 drive access locator；canonical 路径用于内容身份和锁，消费前后校验映射。
F1 两臂完整 context 相同，3952 个现存源文件句柄锁、内容身份及 access/canonical 映射复核完成；
drive locator 在锁内完成名册 SQL 读取与公司行动装配，单折事件覆盖已验收。
这只验证本次存在但内容为空的 WAL，不推广至活跃 WAL；稀疏名册正式 PIT 仍为 `hypothesis_only`。
3952 个市场源文件仅保留已有 content manifest 的哈希引用，未复制，也未为归档重哈希远端全集；
checkpoint/preds 同样保留 SHA 引用。归档载荷与核验范围以 F1 结果报告为准。
