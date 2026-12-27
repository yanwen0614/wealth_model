"""跨平台数据路径配置（Linux 本机 / Windows 实验机）。

为什么有这层：早期实验在局域网另一台 **Windows** 机器上跑，它把本机 ``quant-data/``
（Samba 共享）挂载为 ``Z:``，所以历史脚本里到处是 ``Z:/dev/...``、``Z:/prd/...``。
在 Linux 本机复现时没有 ``Z:``，需要把「Z: 根」变成可配置项，而不是继续写死盘符。

约定
----
- **Windows 实验机**：``Z:`` 根默认仍是 ``"Z:"``，所有历史路径**逐字不变**。
- **Linux 本机**：``Z:`` 根默认 ``~/code/quant-data``（即被 Samba 共享的目录）。
- 两台机器都可用环境变量覆盖：

  ==========================  ==================================================
  ``QUANT_Z_ROOT``            对应 ``Z:`` 的数据根。Windows 默认 ``Z:``；
                              Linux 默认 ``~/code/quant-data``。
  ``QUANT_DATA_ROOT``         未设 ``QUANT_Z_ROOT`` 时的兼容回退（与 quant 仓同名变量）。
  ``QUANT_TRAIN_PARQUET``     训练 parquet 覆盖。
  ``QUANT_LEGACY_PARQUET``    含前视偏历史数据集覆盖。
  ``QUANT_RAW_MARKET_DIR``    原始行情目录覆盖。
  ``QUANT_STATUS_DB``         状态库覆盖。
  ``QUANT_ST_FILTER_DB``      ST/退市过滤库覆盖。
  ``QUANT_INDEX_DIR``         基准指数目录覆盖。
  ==========================  ==================================================

用法::

    from config.paths import RAW_MARKET_DIR, STATUS_DB, INDEX_DIR
    from config.paths import z_path

    # 需要其它文件时按 Z: 语义拼接（Windows 得到 Z:/a/b，POSIX 得到 <root>/a/b）
    path = z_path("dev", "kline", "day")
"""
from __future__ import annotations

import os
import sys
from pathlib import Path, PurePosixPath

IS_WINDOWS = sys.platform == "win32"

# 训练 parquet 文件名（Windows 实验机与 Linux 本机共用同一份 Samba 数据）。
_TRAIN_PARQUET_NAME = "train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet"
# v1.4 全市场面板特征产物（60 raw + 28 面板列）；放在 train_data_t1_v2/v14_panel/。
_V14_PANEL_PARQUET_NAME = "train_data_v1_F60-883a62c3_20130101-20260831_2fb22cbff370.parquet"
# 含财务前视偏差的历史数据集；仅旧实验复现使用。
_LEGACY_PARQUET_NAME = "train_data_v1_F60_20130101-20260831_26c3db036a26.parquet"


def _env_root() -> str:
    return (os.environ.get("QUANT_Z_ROOT") or os.environ.get("QUANT_DATA_ROOT") or "").strip()


def resolve_z_root(*, is_windows: bool | None = None, env_root: str | None = None) -> str:
    """解析「Z: 根」。参数可注入，便于单测不依赖全局环境。"""
    win = IS_WINDOWS if is_windows is None else is_windows
    root = (env_root if env_root is not None else _env_root()).strip()
    if win:
        return root or "Z:"
    return root or str(Path.home() / "code" / "quant-data")


def join_z(z_root: str, *parts: str, is_windows: bool | None = None) -> str:
    """按 ``Z:`` 语义拼接路径。

    Windows 保持历史正斜杠形式（``Z:/dev/kline/day``）；POSIX 用本地根拼接。
    ``z_root`` 为空/未提供时由调用方保证已解析（默认值见 ``resolve_z_root``）。
    """
    win = IS_WINDOWS if is_windows is None else is_windows
    cleaned = [str(p).strip("/\\") for p in parts if str(p)]
    if win:
        base = z_root.rstrip("/\\")
        return f"{base}/" + "/".join(cleaned) if cleaned else base
    return str(PurePosixPath(z_root).joinpath(*cleaned))


Z_ROOT = resolve_z_root()


def z_path(*parts: str) -> str:
    """在已解析的 ``Z:`` 根下拼接路径。"""
    return join_z(Z_ROOT, *parts)


def _env_path(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


# 核心数据路径（单一事实源；脚本/配置从这里取值，不再写死 Z:）
TRAIN_DATA_T1_V2_DIR = z_path("dev", "train_data_t1_v2")
LEGACY_TRAIN_DATA_DIR = z_path("dev", "train_data")

RAW_MARKET_DIR = _env_path("QUANT_RAW_MARKET_DIR", z_path("dev", "kline", "day"))
STATUS_DB = _env_path("QUANT_STATUS_DB", z_path("dev", "quant_data_dev.db"))
ST_FILTER_DB = _env_path("QUANT_ST_FILTER_DB", z_path("prd", "quant_data_prd.db"))
INDEX_DIR = _env_path("QUANT_INDEX_DIR", z_path("prd", "kline_index", "day"))

V14_PANEL_PARQUET = z_path("dev", "train_data_t1_v2", "v14_panel", _V14_PANEL_PARQUET_NAME)

# 默认训练 parquet：优先 v1.4 面板产物（若已放到共享目录），否则回退旧 t1_v2 产物。
# 可用 QUANT_TRAIN_PARQUET 覆盖任一平台的选择。
_DEFAULT_PARQUET_IF_NO_ENV = (
    V14_PANEL_PARQUET
    if Path(V14_PANEL_PARQUET).exists()
    else z_path("dev", "train_data_t1_v2", _TRAIN_PARQUET_NAME)
)
DEFAULT_TRAIN_PARQUET = _env_path("QUANT_TRAIN_PARQUET", _DEFAULT_PARQUET_IF_NO_ENV)
LEGACY_PARQUET = _env_path(
    "QUANT_LEGACY_PARQUET",
    z_path("dev", "train_data", _LEGACY_PARQUET_NAME),
)
