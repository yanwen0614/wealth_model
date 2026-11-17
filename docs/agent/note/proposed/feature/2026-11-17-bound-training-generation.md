# Agent Note: 私有训练 generation 与实际窗口消费绑定

Status: proposed — 独立质量门验收前的接口与设计理由

## Problem

样本元数据的绑定证明不能说明训练侧读取了同一份特征与标签。默认 Dataset 的
excess 均值还只涵盖保留了模型窗口的股票，不能代表所有过滤后源股票的有效标签。
这里需要一个显式新 generation，把真实物理行、完整贡献者、canonical 窗口和
实际返回的 tensor 关联起来。这个工程接口不构成策略经济成功或训练执行许可。

## Decision

`plan_source_build(explicit_source, cfg, limits)` 只读 parquet footer，生成不可变计划。
source_ref 的 declared 级别只描述路径、大小与 mtime 的 metadata 身份；计划列出
窄列位置 pass、宽列 pass 和源文件 SHA256 pass。即使只选择某 RG 的少量行，
压缩读取预算仍计该 RG 的完整所选列块。峰值/产物估计按源总行数保守计算。
计划不自动构建，generation_ref 在显式构建时才确定。

`build_private_training_generation(plan, generation_ref=...)` 要求新独占目录。
窄列按股只保留区间内位置与最多 59 条 pre-start context；宽列只保留对应物理行。
RG 解码前记录 `RG 起点 + 物理行号`，日期排序和过滤保留该列，绝不重编号。
cs/mkt 在同一时间/context 过滤后、分组跳股前对完整截面计算，市场 20 日状态
由原全截面 kernel 一次处理。relative 特征与 canonical valid_starts 由 reader 原核生成。
代码对 NaT、非午夜 daily 时间、重复 code/date 和 canonical 接受但完整标签有效性
拒绝的窗口报错，不以缩减样本掩盖差异。

新标签语义为 `excess_universe=all_filtered_source_codes`：包括没有 60 日模型窗口
但有有效 open-open 标签的股票。有效性要求分母有限且 >0、终点有限且 >=0、
float32 absolute 结果有限、u+11 存在且不超过训练 cutoff。空/NaN/inf 无效。
数值顺序固定为原 open-open float64 → float32 absolute → 原 float64 截面均值
与 excess → float32 excess 存储；类别在 float64 excess 上用配置 bins 离散化，
连续 tensor 保留默认 Dataset 的 clip ±0.5。这与旧 retained-group 均值不宣称 parity。

rowstore 以 owned immutable bytes 保存 F80 feature rows、feature-row 映射、标签、
日期、物理行、context、code offsets/counts、bins；offsets 给出各股分区。
没有模型窗口的股票保留 contributor calendar/标签，feature-row 映射为 -1，不生成窗口。
先求 store 内容摘要，再结合配置/source/dependency/列序/generation_ref 求 generation
摘要，再创建 BindingSpec 与唯一 FrozenSampleBundle，避免 bundle 摘要循环。
同 bundle 传给 foundation 的 `prepare_binding` 与 `bind_consumer`。

`bind_prepared_dataset(prepared, expected_spec, expected_generation_digest)` 仅在
foundation PASS 且 store/config/generation 关联重算一致时返回 BoundDataset 与 receipt。
BoundDataset 强持 BoundConsumer 和同 prepared store；len、code、start、offset、u
来自 bound.bundle，不持 base Dataset，不委托其 getitem。item 返回独立 tensor copy，
正式 binder、public constructor 与 dataclasses.replace 共用构造时校验：store/config/
spec/generation 重算关联及 foundation 同 bundle 绑定均须通过。store 容器、entry、
dtype、shape、字段次序和 payload 长度按精确布局作运行时校验，不能只依赖类型注解。
合法同内容 bytearray/memoryview 在构造时复制为 owned bytes，consumer 持有该不可变
副本；bundle/spec 保留的元数据也须递归不可变。不可变 bytes alias 可复用。
receipt 来自同次验证；构造完成后的 immutable 生命周期无需每次 getitem 全量重 hash。
batch 不得超过冻结 batch_size；不会物化全部滑窗。DataLoader 固定 sequential、
shuffle=False、seed=0（含 seed digest）、drop_last=False、workers=0、pin_memory=False，
这些字段进入配置摘要。receipt 只表示 binding_established，不表示整 epoch 消费完成。

snapshot 只有该 generation 的 bytes、布局与报告；只有 PASS 写完成标记。
磁盘文件不具备 resume 信用，当前进程的 owned bytes 才是权威。
失败保留 FAIL 报告而不产生完成标记。预测 IO/RSS/产物预算超限在读取前拒绝，
构建阶段另检查实际进程峰值 RSS；报告的 OS IO/import IO 保持 UNKNOWN。

## Alternatives considered

- 直接复用默认 Dataset：无法表达所有过滤后源股票贡献者，且不能证明 consumer
  真正读取绑定 generation，故默认链路保持原行为，使用独立显式接口。
- 复制归一化和窗口算法：会产生近似版本漂移，故复用 reader/RelativeScaler/labels/
  cs_mkt 原实现，仅添加 opt-in reader 入口与跳股前 contributor capture。
- 从 latest/cache 命中或磁盘恢复：不能证明本进程 frozen store 的来源关联，故只建
  新独占 generation，并拒绝已有目录、latest 与 glob。
- 为适应元数据审计而重编号物理行：破坏行身份，故真实行号直接传 foundation。
  日历排序和物理行顺序是两个不同维度；此接口不要求物理行随日期单调。
- 仅由正式 binder 检查摘要：public constructor/replace 仍能指向另一 store，故所有
  public consumer 构造共享检查。仅声明 FrozenArray.data 为 bytes 不能阻止实际传入
  可变 buffer，故构造时校验 schema 并把合法 buffer 复制为不可变 payload。

## Consequences

仅支持 training / relative / F80 / seq60 / H10 / excess；不支持 caps、max_codes、
gate、sample_weight、其他 normalize 或 validation。supervised validation 需要角色扩展。
源文件 hash 与当前过滤映射只证明本地字节和本次构建对应，不验证源 PIT、数据生成
过程、文件系统防篡改或模型实际训练。foundation 中 verified 也是本地声明范围内的
证据，不应转写为真实源数据的通用因果认证。唯一预期执行证据是显式 mini fixture；
生产 source、旧 cache/index、模型、optimizer、GPU 和账户均不在本切片执行范围。
