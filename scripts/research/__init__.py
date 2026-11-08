"""研究脚本（只读实验入口；生产代码禁 import）。

本包内涵两类脚本：

- **滚动验证主链**：``walkforward_folds`` / ``walkforward_train`` /
  ``walkforward_eval`` / ``walkforward_fullcalendar`` / ``walkforward_continuous``
  与 ``neighborhood_validation`` / ``staged_policy_sweep``。
- **实验与诊断复现入口**（对应 ``docs/research/`` 下报告，报告内写明调用命令）：
  - 置换：``perm6_run``（引擎层）、``perm_restricted``（构造函数/校验）、
    ``perm_formal``（正式 80 条批次）
  - E 组：``egroup8_run``（中枢）、``egroup8_actual``（主 actual 口径）、
    ``egroup8_continuous``（连续账户）、``egroup8_summary``（汇总）
  - 建仓预算：``entry_budget_run``
  - 面值退市过滤：``parvalue_v2`` / ``parvalue_summary`` / ``parvalue_continuous`` /
    ``build_close_cache``
  - 诊断：``weight_drift_d0``、``grid_stability``、``seed_compare``

**调用方式**：``uv run --project . python -m scripts.research.<name>``。
脚本以 ``Path(__file__).resolve().parents[2]`` 定位仓库根，产物写 ``logs/``。

依赖关系（迁移后保持可导入）：``egroup8_run`` → ``perm6_run``；
``perm_formal`` → ``perm6_run.run_one`` + ``perm_restricted.build/validate``；
``egroup8_actual`` → ``egroup8_run`` + ``perm6_run``；
``egroup8_continuous`` → ``egroup8_run``；
``entry_budget_run`` / ``parvalue_v2`` / ``parvalue_continuous`` → ``egroup8_run``；
``parvalue_continuous`` → ``parvalue_v2``。

**生产代码禁 import 本包**。
"""
