# Agent Note: 私有训练 generation 与实际窗口消费绑定

Status: proposed — 独立质量门验收前的接口与设计理由

## Problem

样本元数据的绑定证明不能说明训练侧读取了同一份特征与标签。默认 Dataset 的
excess 均值还只涵盖保留了模型窗口的股票，不能代表所有过滤后源股票的有效标签。
这里需要一个显式新 generation，把真实物理行、完整贡献者、canonical 窗口和
实际返回的 tensor 关联起来。这个工程接口不构成策略经济成功或训练执行许可。

## Decision

`plan_source_inventory(explicit_source, cfg, InventoryLimits)` 只读 metadata，生成
窄三列 `code/kline_time/is_trading` 的 InventoryPlan，不自动执行。显式
`build_source_inventory(plan, inventory_ref=...)` 记录过滤后的 physical rows、dates、
context、code offsets/counts、逐 RG 源/选中行数与 Arrow 解码载荷测量，返回 owned
SourceInventory。没有模型窗口的股票同样保留。inventory 不含 features/y，不产生
training receipt，也不是 PreparedGeneration。
窄阶段预算包含实际规划 metadata read 与执行 read，二者分别报告。
`metadata_io_limit` 可显式限制 metadata-only 规划本身；据 inventory 生成宽计划时也能
用剩余窄阶段账本限制额外 metadata read，而不启动宽解码。超额立即停止，不扩预算。

`load_source_inventory(inventory_ref, expected_digest, explicit_source=..., cfg=...)`
只加载指定 snapshot，核验字段布局、源 parent/path、配置、日期、digest 与 payload。
加载后 payload 属于新进程的不可变 bytes；文件后续变动不改变已加载对象。公开
replace 的同内容 bytearray/只读 memoryview 会复制，形状、容器或内容矛盾会被拒绝。
inventory 的跨工具加载不继承任何 producer/consumer 同 object 信用。

`plan_source_build(..., inventory=..., full_source_sha256=False)` 据精确保留行数生成
宽计划，分别列 narrow pass、宽列完整 RG chunks、metadata 预留和可选全文件 hash。
单 RG 解码估计含完整块压缩/解压/Arrow buffers，绝不按选中行比例缩小。
常驻、读取转换、截面 kernel、冻结/binding 各阶段的估计存活量显式列出，取阶段峰值；
产物估计使用实际 retained rows。估计不能代替实际进程 RSS 或 OS IO 证明。
缺 inventory 的兼容 mini 调用只先给窄计划，宽 cardinality/产物估计保持 pending，
显式 build 在完成 inventory 后先收紧预算再宽读；没有 latest/cache fallback。
generation_ref 在显式构建时确定。整个源 SHA256 只作可选加强证据，按完整文件大小
单独计费；没有它时不声称整源内容认证。

`build_private_training_generation(plan, generation_ref=...)` 要求新独占目录。
窄列按股只保留区间内位置与最多 59 条 pre-start context；宽列只保留对应物理行。
RG 过滤前记录 `RG 起点 + 物理行号`，日期排序和过滤保留该列，绝不重编号。
宽 pass 每 RG take selected positions 后释放完整解码表，并核对 code/date/is_trading/row
与 inventory 一致。读取前后核源 stat/schema/footer 身份；漂移拒绝发布 complete。
selected decoded projection、inventory、配置及源 refs 纳入 generation 身份。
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
batch 不得超过冻结 batch_size；不会物化全部滑窗。v1 DataLoader 保持 sequential、
shuffle=False、seed=0、drop_last=False。v2 的 immutable LoaderSpec 将 sampler/shuffle/
seed/batch_size/workers0/pinfalse/drop_last 与 seed digest 纳入配置摘要，工厂拒绝与
generation 不同的参数。binding receipt 仍只表示 binding_established。

v2 generation 显式接收 supervised_train_bounds 与 SplitBounds：训练 split 在训练协议
内，validation 标签区间严格位于 train_end 后；过滤使用 label_start/endpoint_cutoff，
context 可预热但不是标签，future endpoint 不超过 cutoff。SourceInventory 的两个角色
都只提供 own calendar，不继承 producer/consumer 信用。每个 generation 重新创建同
FrozenSampleBundle 的 producer/consumer，并要求显式 expected_role。

BoundDataset 的 label_dates/label_returns 直接用同 bundle 的 code/start/offset/u 取值；
日期是窗口末标签日而非 future endpoint，returns 是独立 float32 copy。preprocessing
metadata 来自真实 relative normalizer、bins、输出列序、核代码摘要和过滤策略；不造
index/scaler placeholder。角色/日期/loader 与 preprocessing family 分开绑定。

make_bound_loader 返回真实 DataLoader。metadata adapter 强持原 bound_dataset，批次的
ids/date/payload 同时取自实际被 sampler 索引的样本。一个实际 EpochSampler 只生成一次
排列，计划记录这份排列，DataLoader 执行同一对象；drop_last 只计划实际会加载的前缀。
epoch RNG 摘要来自实际 sampler/loader 两个 CPU generator；只有实际迭代耗尽后才有
end。make_bound_supervision 直接 lazy import canonical training.bound_supervision 类，
不复制类型，不通过另一 sampler 猜顺序。yielded metadata 仅表示送出，optimizer/forward
确认及 completed receipt 由实际 Trainer 完成；UNKNOWN 起止不能成为 completed。

snapshot 只有该 generation 的 bytes、布局与报告；只有 PASS 写完成标记。
磁盘文件不具备 resume 信用，当前进程的 owned bytes 才是权威。
失败保留 FAIL 报告而不产生完成标记。预测 IO/RSS/产物预算超限在对应阶段读取前拒绝，
构建阶段逐 RG 检查实际逻辑读与进程峰值 RSS。逻辑 IO 是返回的 read 字节，decoded
bytes 是添加 synthetic locator 前的 Arrow Table.nbytes；OS IO/import IO 保持 UNKNOWN。
InventoryLimits 默认窄阶段 128 MiB IO、1 GiB RSS、64 MiB 产物，宽阶段另由
BuildLimits 明确约束。逻辑读上限在文件 read 前检查，RSS 观测仍不能预防每个 native
分配的瞬时峰值；单 RG 预测超限也会在开始宽解码前拒绝。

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
- 全源行数乘通用常数估峰：源前史长度不能代表实际 retained rows，故先明确执行窄
  inventory，再按精确 cardinality 与整 RG 解码代价规划宽读。全文件 SHA 的 IO 也不能
  混作每次 selected projection 构建的不可替代门，故提供单独计费的显式选项。

## Consequences

仅支持 relative / F80 / seq60 / H10 / excess；v1 仅 training，v2 显式区分 training/
validation。不支持 caps、max_codes、gate、sample_weight 或其他 normalize。
缺少全文件 hash 时，只验证 source metadata/inventory/实际选中 decoded projection
与本次消费的一致性，不认证整源内容。可选全文件 hash 与过滤映射也不验证源 PIT、数据生成
过程、文件系统防篡改或模型实际训练。foundation 中 verified 也是本地声明范围内的
证据，不应转写为真实源数据的通用因果认证。有效执行证据仅来自显式 mini fixture；
CPU 随机 tiny CNN 可用真实 loader 完成分类 optimizer step、validation RankIC 与
receipt/checkpoint 核验，但不认证生产安全初始化、PIT 或策略经济成功。生产 source、
旧 cache/index/weights、GPU 和账户不在这些 mini 验证的执行范围。
