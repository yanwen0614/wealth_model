"""研究脚本（只读实验入口；生产代码禁 import）。

本包内涵两类脚本：

- **滚动验证主链**：``walkforward_folds`` / ``walkforward_train`` /
  ``walkforward_eval`` / ``walkforward_fullcalendar`` / ``walkforward_continuous``
  与 ``neighborhood_validation`` / ``staged_policy_sweep``。
- **实验与诊断复现入口**（对应 ``docs/research/`` 下报告，报告内写明调用命令）：
  ``egroup8_run``（E 组执行链中枢）、``perm6_run``（固定置换引擎层）、
  ``entry_budget_run``（建仓预算 fixed_nav）、``parvalue_v2`` / ``parvalue_summary`` /
  ``parvalue_continuous`` / ``build_close_cache``（面值退市过滤）、
  ``weight_drift_d0``（权重漂移与静态调仓）、``grid_stability``（参数网格统计）、
  ``seed_compare``（训练阶段 seed 对比）。

**调用方式**：``uv run --project . python -m scripts.research.<name>``。
脚本以 ``Path(__file__).resolve().parents[2]`` 定位仓库根，产物写 ``logs/``。

依赖关系（迁移后保持可导入）：``egroup8_run`` → ``perm6_run``；
``entry_budget_run`` / ``parvalue_v2`` / ``parvalue_continuous`` → ``egroup8_run``；
``parvalue_continuous`` → ``parvalue_v2``。

**生产代码禁 import 本包**。
"""
