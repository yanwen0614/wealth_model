# Agent Note: half_year 多 seed 历史验证协议

Status: proposed — 准备工具可生成计划及集成，研究执行与多父 consumer 门尚未完成

## Problem

half_year 主档账面代理为 6/10，退市股归零敏感性为 5/10；G-A 的
F1/band10 只证明退化一致性。旧 seed42 十折训练身份包含九个 HEAD，旧 grid1
采用 expanding 且含 dropout 扰动，都不能作为同快照 half_year 集成证据。

本协议独立于[失败结构分析](../feature/2026-11-13-failure-threshold-structure.md)，
仅规定 seed 研究准备与将来的执行门，不取代该分析中的其他研究方向。

## Proposal

固定一个新的代码快照 H，重新训练 seeds 42/123/2024 × F1–F10 共 30 个模型。
完整继承 v2 的 half_year 折窗；训练半年、验证半年、测试半年。
30 次 fullcalendar 推理后，每 seed 各十折及等权 ensemble 十折，共 40 次主档评估。
不能将旧 checkpoint 填入这 30 个训练槽，不能删折、挑 seed、按结果学习权重。

训练配置按旧 half_year 十折 config 核对：batch1024、lr0.0012、workers2、
epochs50、patience5、早停 rank_ic、AdamW wd1e-5、CosineWarmup warmup3、
relative/F80/seq60/H10/excess、每股 maxwindows250、dropout0.3、
loss_on_device=false、cudnn_benchmark=false、prefetch=null。
推理 batch256/workers0/devicecuda 是本研究统一提案，尚无该研究的验收证据。

科学配置使用 `halfyear_seed_science_v1`：完整 CNNTransformerConfig 固定为
F80/seq60/classes52/cnn_out128/d_model256/nhead8/layers4/kernels[1,3,5,7,10]/
dropout0.3/gate_head=false。MODEL=cnn_transformer、model=CNNTransformer、
criterion=EMDLoss、EMLossConfig={p:2,label_smoothing:true,smooth_eps:0.1}；
DUAL_HEAD/PURE_REG/GATE_HEAD/SAMPLE_WEIGHT 均 false。相关回归、门头、样本权重和
retail 分支参数也按真实 config 固定，即使分支未启用也不接受其变化。
除明确列出的设备、输入路径、seed、折窗、日志/缓存控制与位置及独立核验的 preprocessing，
config 其余整个字典须与冻结科学配置相同；未知顶层或模型/损失分支键也拒绝。
每个父均对冻结配置核验，不以三父彼此相同代替。plan、每个节点与 ensemble meta
记录同一完整科学配置、schema 和规范 JSON SHA256；父记录引用该摘要。

NPZ 只有 exp_ret/true_ret/dates/codes，缺少 52 类概率。
集成严格按固定 seed 顺序，在 float64 下对三份 exp_ret 取算术均值；
不取 rank 均值、不标准化。三父须有完全一致且唯一的 date/code 键集；
缺 seed、缺字段、重复键、非有限 score、标签值或 NaNmask 冲突均停止。
true_ret 是 excess 标签，仅保留一份作诊断，不参与交易排名，不解释为原始收益。
交易排序遵循分数降序、code 升序 tie；集成文件规范为日期/code 升序。

每份父产物校验 checkpoint/config/run_identity/NPZ/meta 的实际 SHA256，
核对快照、协议、折窗、seed、F80 列序、bins/centers、预处理与数据身份声明。
完整源数据内容 SHA 的新鲜验证是执行前单独的门；父文件哈希不能代替它。
三份 NPZ 必须是不同物理文件：核对 canonical path、系统 device/file_id 和 samefile，
同路径、相对/符号别名、hardlink 均不能充当独立 seed 来源；物理身份未知即拒绝。
独立文件内容 SHA 完全相同不构成拒绝理由。该检查不替代各父 checkpoint/config/
run_identity/meta 与 NPZ 的关联校验。
推理 meta.parquet/parquet_size 与 config 输入、run_identity.parquet 和 study 输入声明
绑定；相对源路径按研究 checkout 根解释，access/canonical 关系落盘，不读取源内容。
NPZ 直接重算样本数、finite/NaN 标签计数、partial/complete、首末信号日、逐日计数和
唯一信号日数，对照 meta 与 declared_window.trading_days；不把声明当作数组事实。
完整真实交易日历仍继承父 producer 的校验声明，本准备工具不查询行情日历重新认证。
源数据截至 2026-09-30；若引用旧输入 manifest 的 SHA，须标 reused，
不能将 size/mtime/path 写成内容 SHA，也不能写 fresh_full_validated。

所有历史 test 已用过，因此只称开发期历史验证。集成或多数 seed 成功不能说明
干净 OOS、真实税后资金预算、参数稳定性通过或通用因果证明。
主档固定 target100/sell500/退出600、最多十只，税口径 pretax，真实费用按历史执行日。
target-only 不包含 rolling、18 点网格或正式 #7/#8/#9 覆盖。

## Execution gates and stop rules

1. 研究 review 和独立代码质量门完成后冻结 H；执行前重新全量核验输入内容身份。
2. 启动器须持有真实子进程对象记录 child exit，使用全局 owner guard；
   资源 probe 未知必须 WAIT。不得复用硬编码 expanding/seed42 的旧 tmp driver。
3. 训练或推理失败、身份冲突、键覆盖变化、标签冲突即停止该依赖链并报告；
   不以零分、交集或替代 seed 补齐，不因历史测试表现改变配置或预算。
4. 新多父元数据需要显式 reader 与等价性门。当前旧 validator 明确拒绝
   kind=seed_ensemble；十个 ensemble eval 节点保持 BLOCKED，不能假塞单 checkpoint。
5. 40 小时仅为训练预算，不是时长保证。旧日志训练 138.92min ×3=6.95h，
   50 epoch 外推约30.38h，均不含数据准备、推理、集成与评估。预算耗尽停止并报告，
   不临时减少折、seed、epoch 或改变 early stop 后将其标为同一完整研究。
6. 完成后必须并列报告全部 seeds 和 ensemble 的十折结果、失败/缺失及归零敏感性；
   不仅报告最优 seed。当前准备工具没有执行过这些研究任务。

## Alternatives considered

- 复用旧 seed42 或 expanding/grid1：身份和协议不一致，不能支持同快照结论。
- rank 平均、标准化或学习权重：改变已冻结的 score 平均问题，引入事后自由度。
- 扩展整个旧身份体系与账户 provenance：本工具范围有界，先阻断 ensemble eval，
  待多父消费与等价门独立完成；不把单父字段借给全体父模型。
- 完整进程调度框架：准备阶段只需要可测试的纯逻辑和确定 job 表，启动器另立执行门。

## Consequences

plan 生成 100 个依赖节点，90 个接口 stage-ready、10 个 ensemble eval blocked。
全部 execution_ready=false；stage-ready 只表示命令接口已具备，不代表数据、GPU、
consumer 或执行授权门已满足。产物仅首次写入独立 tmp generation，completion marker
最后写入；调用方必须要求 marker，旧冻结实验根不作为输出。
