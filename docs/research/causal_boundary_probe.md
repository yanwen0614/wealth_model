# 本地小切片因果边界探针

状态：**冻结代码 `9e52acb5109ecffef3b61fcf23e380b7fb5a5bec` 的一次合成dataset边界/故障灵敏度运行获独立 `RUNTIME_PROBE PASS`。**
运行结果名称仍为 `PASS_SYNTHETIC_DATASET_AND_SENSITIVITY_ONLY`；14个Python文件静态编译及scoped ruff通过，9项定向测试通过；typecheck未执行。
本工具不提供历史十折因果性、完整源 PIT 或逐位可重训认证。
决策理由见 [Agent Note](../agent/note/implemented/testing/2026-11-14-causal-boundary-probe.md)。

## 输入及覆盖

- 基线：CNN `7da388071b8d58eeccf1ae281b4f2d7a1c103ea4`，生产 data/training/config/train.py 不改。
- 虚构 SYN_A～SYN_F，2019-05-01～2021-03-31 的确定性工作日日历；不是实际交易所日历。
- 正常交易、长停牌、历史不足、仅窗前存在、仅窗后出现及跨窗断档均在夹具中。
- 每个输入副本最多5,000行/16 MiB，52批准 raw 列及辅助列，小 row group=73。
- 日期：train 2019-10-01～2020-03-31；val 2020-04-01～2020-09-30；test 2020-10-01～2021-03-31。
- seq60/H10/relative/excess；cs16+mkt11+共享 mask，真实 `ParquetDataset` 输出F80。
- cache关闭、无窗口采样、无黑名单、无 scaler 文件、CPU `__getitem__`，不构建 DataLoader/模型。
- 首/中/尾三个实际样本核x等组窗口转置、y等末日discrete、ret等float32的clip±0.5后excess。

独立 oracle 逐行选 start 前最后59条有效历史行，窗口及标签用价均有完整键集。
训练窗的完整文件、未来污染副本和物理截断副本应产生相同窗口、F80及有效标签。
窗内 cutoff=2020-01-15 的前缀特征要求逐位相等；标签只比较每个 excess 参与者的
所有价格依赖均不越 cutoff 的日期，并单独核对参与集合。跨 cutoff 标签不要求相等。

私有故障：context58、end 后多一行、raw roe shift(-1)。只有对应指定规则失败才记检测成功；
普通异常、路径错误和超时都不算灵敏度通过。
每次真实 dataset 装配记录 row-group 解码、返回行、精确过滤行及窗口/标签依赖。
这是应用层轨迹，不是 OS syscall/原生库文件访问的完整拦截。

## 公告函数阶段

显式提供本地 quant repo 和40位提交才冻结 `_shared_utils.py`、`financial_preprocessor.py`。
前者直接加载；后者只执行源码中的 `_dedupe_consolidated_report`、`_effective_report_date`、
`_asof_cum_matrix` 及类型集合。输出保留 Git blob、字节SHA、提取方法范围。
股本双时间/首值/迟到旧状态、财务旧版保留/T+1/未来更正均有小正负对照。
未提供源码身份时为 `BLOCKED`；未测完整 exporter/TTM/真实原始事件或数据导出绑定。

## 执行边界与凭据

已验证运行 generation 为 `causal_probe_9e52acb_window1`；重新执行仍须明确串行资源窗口。
使用既有主仓 `.venv/Scripts/python.exe`，不安装/更新环境。
owner 入口为 `python -B -m scripts.research.causal_boundary_probe --owner --execute --expected-head <冻结完整SHA> --out <generation>`。
`<generation>` 必须是本工作树 `tmp/causal_probe_<唯一名称>` 的新目录。
可选追加 `--quant-repo <本地目录> --quant-commit <40位SHA>`；无远端 Git 操作。

长任务由 tmux 启动，cwd显式指向本工作树。owner 串行持有 prepare、正例、三类故障、
公告函数和纯 oracle 单测子进程，保存 argv/PID/真实退出码及日志；每 child 超时90秒。
负例预期exit10及指定 `DETECTED_FAULT`；正例预期exit0。
该次运行CPU单线程；5秒采样整树观测峰值0.604633 GiB、后代0.585377 GiB，host available最低3.658894 GiB。
启动前3次、间隔5秒的host available样本均≥4 GiB；运行期只观测，未强制RAM cap。
公告和unit较短，held PID没有RSS样本；采样峰值不代表完整瞬时峰值。1～2 GiB仅为资源预计值。

输入来源固定为本工具自产夹具；不接受生产 parquet/checkpoint/SQL/缓存路径参数。
读取限制属于工具接口及 reader 路径校验，不等于操作系统沙箱保证。
owner/私有启动器要求显式expected HEAD；owner及每个worker持续核HEAD，并拒绝source scope
内staged/unstaged/untracked差异。实际源码SHA及快照继续消费前后核验，输出 `OWNER_REPORT.json`、`MANIFEST.json`。
source scope包括data/training/config/train.py、脚本包入口、本probe代码及定向测试，不要求无关文档无改动。
原始四份fixture在消费后重新核SHA。
公告stage缺失时明确 `all_declared_stages_passed=false`，不能报全范围探针通过。

验证选择限本工具的正负stage、`tests.unit.scripts.test_causal_boundary_probe` 及新增文件静态检查。
现有因果性审计结论与主策略/数据规则均不因本工具新增而改变。

## 已验证运行的范围和永久凭据

| stage | held child实际exit | 验收范围 |
|---|---:|---|
| prepare | 0 | 自产小夹具、指定quant Git blob冻结 |
| positive | 0 | 完整选行/窗口键、真实CPU F80、首中尾x/y/ret绑定 |
| context58 | 10 | 指定selected_rows违例：521→520 |
| end_extra | 10 | 指定selected_rows违例：521→522 |
| feature_shift | 10 | 指定prefix_features违例，SYN_A/2020-01-15/roe首次不同 |
| announcements | 0 | 指定冻结函数夹具及六个错误对照 |
| unit | 0 | 9 tests，OK |

无普通异常或超时；外层held child4268真实exit0。end后污染与物理截断各比较521行特征及311个训练标签；
前缀比较362行特征、152个安全标签，并独立约束excess贡献者及其全部价格依赖。
训练/验证/评价窗口为311/414/588。运行源码27份经SHA核对，其中13份生产Git对象仅CRLF/LF不同。
公告函数来源为quant `990e3d03e1f9abc6b6b9e54c523b0bc9278c7981`，仅验证函数夹具，不是完整exporter/TTM。

永久root：`D:/code/cnn_evidence/causal_boundary_probe_9e52acb_20261114`。
原运行/监控85载荷12,964,994 B经QG独立重hash坏0；永久保全manifest登记102载荷13,048,994 B，不含其自身。
`MANIFEST.json` SHA256为 `04501c6797edae090dc1f2da64b8917dd3b5fc1102d2b0e8a33118af9e31d96a`，保持原字节不回写。
独立结论绑定于另增子目录 `qg_runtime_msg_1da99a0d7001b2TnS14c6i68JL/` 的receipt和原文快照，不纳入原seal。
QG session：`ses_e2581bce8ffe8HYkcsznb1e2GJ`；message：`msg_1da99a0d7001b2TnS14c6i68JL`。

尚未验证：历史十折运行时IO、整体源PIT、真实生产source→context/窗口独立全闭环、逐位可重训。
合成小输入结果不证明当前生产数据有或没有泄漏；后续文档提交也不改变该次运行绑定的9e52代码身份。
