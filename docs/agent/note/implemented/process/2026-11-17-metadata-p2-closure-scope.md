# Agent Note: metadata P2接续的closure口径

Status: implemented — closure口径保留；companion真实输入已主接收，旧operator及UNKNOWN不改判

## Problem

LGDW真实P1的已审runtime闭合契约与新增operator的更强identity census必须分列。runtime持有根进程的wait/native0、outer/worker闭合及own lease释放已有独立证据；operator另有五次身份获取UNKNOWN，不能相互覆盖为全局成功或全局失败。

本note仅拥有本次LGDW P2接续的closure准入口径，不替代[QG只读资源profile](2026-11-15-qg-readonly-resource-budget.md)的选择理由，也不改变runtime或源代码。

## Decision

main选择原已审的“runtime-owned held roots＋实际observed identities”范围，依[独立处置报告](/D:/code/cnn_evidence/LGDW_real_input_P1_disposition_20261117_0001/REPORT.json)接受P1真实partial，并以[单独P2授权](/D:/code/cnn_evidence/LGDW_real_input_importfix_20261117_0001/MAIN_P2_CONTINUATION_AUTHORIZATION_0001.json)允许metadata-only接续。该口径不是kernel job或all-spawn native census，也没有关闭那五个UNKNOWN。

当前真实输入由[companion主接收](/D:/code/cnn_evidence/LGDW_P2_companion_revision_20261117_0001/MAIN_INPUT_ACCEPTANCE_0001.json)确认：P1四hash流及一次benchmark JSON合计152,186,517B仍是其partial，完整输入接受还绑定真实companion P2、zero-context与独立核验，不把原P1单独改成完整输入通过。operator已持有的190个native身份wait0不覆盖其余五次OpenProcess87失败；operator exit1/closingfalse及五个identityUNKNOWN永久保留，不补0、不改PASS。

UNKNOWN记录缺少ctime/native身份、argv、尝试时点等可连接信息。runtime中PID27072/3976的历史closed行不能仅凭PID与UNKNOWN实例join，其余三个也没有runtime行。psutil同对象create_time缓存的局限可以解释分类路径，不能证明这五个就是短命Git、已退出或属于某个已闭实例；不以当前PID查询改写历史归属。

选择该范围是保持原reviewed资源/闭合语义及实际partial信用，不把后来新增的all-native census临时变成原契约门槛。此选择只适用于精确请求与本次单独授权；未来若要求更强闭合证明，须事前获得对应身份/持有边界并另行审定，不能把本次限制扩成全局保证。

outer/supervise成功actual ledger未导出，全actor实际读取aggregate仍为UNKNOWN。保留已测组件；forecast只是有限授权上界，不能借hash、退出码或预算上界冒充精确actual，也不新增“完整actual必须可回补”的接续门。

P2继承同一monotonic start `696644.609` 与最早deadline `711044.609`，不重置四小时，不重跑P1。P2只读metadata，context的open/hash/parse字节须为零；原fresh admission/strict gate、held实际wait/native、own lease及已审closure仍生效，foreign实例或锁不处理。资源拒绝或过期如实保留，不自动重试。

## Alternatives considered

- 要求严格历史all-native census才接续：需要当时未记录的spawn/handle/身份资料；现材料不足，main不选择以无法回补的历史追证替代原已审范围。
- 现在查询PID、重跑P1或修改monitor来补历史：只能产生新的观察，不能连接旧UNKNOWN实例，不采用；更强未来监控应另审，不能倒改原证据。
- 将UNKNOWN当0、把operator失败改PASS，或把forecast当actual：混淆实例、范围与测量，拒绝采用。

## Consequences

真实companion P2及完整输入已按限定范围获得main接受；closure仍仅held roots＋reviewed observed identities，原P1 operator、五UNKNOWN及旧P2 matching-root UNKNOWN全部保留，不变成整体operator成功或全进程无存活证明。已知worker precharge不是最终actor总额，完整actual aggregate与OS physical IO仍UNKNOWN。

本口径和输入接收不自动授予新账户、训练或科学/税/PIT/OOS信用；单F3的另行账户接受及研究处置见[停止loss-only扩折决定](2026-11-17-lgdw-f3-stop-loss-only-expansion.md)。原P2授权与deadline记录保留，不重用旧尝试为新运行权限。

源H `7e729f907426d71b09ced012e922ab5ecdc17c7d`、原runtime、旧refs与冻结失败记录不改。不新增LGDW科学门，不更新学习方向或算法选择；未知测量及operator失败保持原样，后续事实只能追加到其真实范围。
