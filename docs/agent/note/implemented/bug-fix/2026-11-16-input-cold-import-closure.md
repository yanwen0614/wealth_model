# Agent Note: 输入验收的冷导入闭包修复

Status: implemented — 外部修订限定CODE及LGDW:F3真实输入已获main接收；原失败与未知保留

## Problem

LGDW输入验收的closed registry正确拒绝了未登记的冷导入依赖，失败关闭本身不是缺陷；缺口在于声明闭包没有覆盖真实解释器的source/cache选择及后续actor导入路径。warm handler或default返回只证明相应有限路径，不能证明cold执行组合可达。

原真实失败及A/B独立binding保留原结论：前者未到真实后续门禁，未测IO/source-after/deadline仍为null；后者只定位一个导入语句的缓存/顺序因果，不提供整个调用链信用。新修订不能据此把旧失败改为通过，或将null补成0。

## Decision

已采用[TD设计](/D:/code/cnn_evidence/LGDW_input_import_seam_TD_design_20261116_0001/DESIGN.md)与[冷入口矩阵](/D:/code/cnn_evidence/LGDW_input_import_seam_TD_design_20261116_0001/ACCEPTANCE_MATRIX.md)的“两处dead依赖删除＋精确runtime闭包”。[限定CODE接收](/D:/code/cnn_evidence/LGDW_input_qg_importfix_20261116_0001/MAIN_CODE_ACCEPTANCE_0001.json)只认证所绑定外部修订及合成工程范围；真实输入另由[companion输入主接收](/D:/code/cnn_evidence/LGDW_P2_companion_revision_20261117_0001/MAIN_INPUT_ACCEPTANCE_0001.json)确认，不能将两种信用倒授原失败。

### 最小依赖删除与精确闭包

- outer的未使用`owned_process`导入不承担真实held supervisor工作，因此在新revision删除，保留实际`subprocess.Popen`、native身份、wait及closure路径。
- supervise对生产`owned_process`的patch/restore没有作用于真正被调用的local owned runtime，因此连同其dead重依赖导入删除；真实运行入口与过期deadline拒绝必须保留并验证。
- 仍必要的study/evidence validators不删除、不复制替身以绕guard。五个actor——outer、supervisor、阶段一worker、metadata owner、阶段二worker——及错误/失败导出路径，均需完整登记。

runtime registry须按已审调用边形成可重建的精确leaf清单：source、已有cache、source fallback及预期不存在的cache分别绑定路径、存在性、SHA/bytes/stat、允许actor/phase和有限打开次数。解释器须绑定executable/base runtime、实现/version/cache tag与原`-B/-u/site`行为；`-B`不等于禁止读取已有cache，预期缺失cache意外出现应拒绝，不能静默换版本。

importer的pin读取与其后direct open分别计量，失败open也需按既有规则记录；重复导入在各fresh actor的额度和actor-summed上界中出现，不能把单进程上限叫全局总量。二进制snapshot连续性、实际runtime指纹、应用计量与未覆盖native-loader IO分开声明，不冒称OS级全IO证明。

只准列举精确路径及有限配额，不开放stdlib/site-packages根或suffix wildcard；不删cache、不编译到共享环境、不替换site/PYTHONPATH或改用`-I/-S`。新cold缺项应停止并修订完整inventory，不在真实尝试中逐个临时放行。

### 验证与失败证据

冷组合保留矩阵的真实guard边界：安装后才导入study/evidence，再绑定明确列举的synthetic metadata/source oracles，不能先导入以取得patch对象。原handler、guard、Popen、wait、typed exit与closure不替换为成功stub；必要oracle替换须明示其未验证的科学/来源范围。

source/cache/fallback、解释器身份、actor/phase配额、deadline、context/alias与阶段二排除规则均须正反验证。早期导入失败要有受限首错误及实际可得ledger导出，不能再靠未登记traceback依赖掩盖首错；child未创建则exit为null，已创建非零退出不能按report改成0。qg_driver仅可为必要的早期失败导出做有界调整，不借机重构业务validator。

冷导入精确字节、私有组合与真实输入是三种信用。当前CODE接收含独立P1三actor冷组合及guard子集，作者P2/native回归仅绑定、未被独立重跑；真实Pyright exit1及继承项保留，不称TYPE0。私有P1/P2只标`PASS_SYNTHETIC_METADATA_IO_COMPOSITION_ONLY`，资源NO_CHILD及warm/default不能替代真实执行。原Popen、继承deadline、UNKNOWN/foreign、own lease规则不放宽，也不保证未来所有路径自动通过。

## Alternatives considered

- 只删首个import：不能覆盖后续必要study/evidence及错误分支，故不足以完成冷闭包。
- 只预热`__future__`或handler：可能隐藏未计量的先行读取，且不覆盖其他fresh actor，不能作为完整修复。
- 使用目录/suffix wildcard或暂时停用guard：破坏封闭路径与计量契约，不采用。
- 显式、受计量bootstrap：在固定seed、独立计量和相同后续closed registry下具有可行性；本方案不选其新增phase与缓存证据复杂性，保留精确闭包而非隐式预热。

## Consequences

本note仅记录工程修复理由，不增加LGDW科学门。生产H `7e729f907426d71b09ced012e922ab5ecdc17c7d`、旧H/refs、四个真实context、源/模型/core及ENV不改；原八helper、577 manifest、AUTH85f987、失败输出、A/B、expected与ledger保持冻结，旧AUTH已消耗不得复用。

LGDW:F3真实输入已由独立验收与main接受；它不是仅凭synthetic升级的READY，后续账户仍绑定独立READY/AUTH与实际消费。技术输入信用不关闭历史训练绑定、PIT、正式税或干净OOS；完整actual IO aggregate及旧operator UNKNOWN继续按原证据保留。本note不授重试或新账户，不回写原helper、失败及manifest。
