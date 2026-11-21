"""滚动验证：按折训练单个模型（预注册 §3）。

**这是独立训练循环，不是 ``training.Trainer``**——预注册要求早停指标为
**val RankIC**，而现有 ``Trainer``（``training/trainer.py``）只支持 val loss 早停
（``EarlyStopping`` 以 ``-val_loss`` 为分数），且没有可插拔 val metric 的钩子。
按「不改主链路」的约束，本脚本自带轻量循环，**复用**下列既有组件：

- 配置装配：``train.make_default_config`` / ``train.parse_args`` /
  ``train.apply_args_to_config`` / ``train.build_parquet_data_config``；
- 数据：``ParquetDataset.create_dataloaders``（含 relative 预处理与跨折缓存隔离）；
- 模型/损失/优化器：``training.factory.build_model/build_criterion/build_optimizer_scheduler``；
- 批次解包与损失调用：``training.batch._unpack_batch/_unpack_outputs/_compute_loss``；
- checkpoint：``training.checkpoint.save_checkpoint``（dict 格式，eval 可读）；
- RankIC：``data.labels.rank_ic``（逐日截面后取日均）。

与 ``Trainer`` 的差异清单（逐条，便于复核）：

1. 早停指标：本脚本支持 val RankIC（默认，预注册口径）或 val loss
   （``--early_stop_metric val_loss``，降级口径必须显式选择并在报告声明）；
   ``Trainer`` 恒为 val loss。
2. 无混淆矩阵/训练曲线/``epoch_metrics.csv``；改为写 ``epoch_metrics.json``
   （每 epoch train_loss / val_loss / val_rank_ic / lr）。
3. 不做零售模式（retail）分支、不做阈值校准、不做封存清单。
4. scheduler 步进在早停判定之后一次性 ``step()``，与 ``Trainer`` 同序。
5. 最佳 checkpoint 由 RankIC 提升触发（而非 val loss 下降），payload 格式沿用
   ``training.checkpoint``，因此 ``scripts.eval_bins_mapping`` 可直接读取。

VAL 只用于早停；TEST 窗在本脚本中完全不读取。

用法：
  uv run --project . python -m scripts.research.walkforward_train --fold F5 --dry-run
  uv run --project . python -m scripts.research.walkforward_train --fold F5 --seed 42
  uv run --project . python -m scripts.research.walkforward_train --all --num_workers 0
  # 半年训练协议（NEXT_EXPERIMENT_PLAN §8.1）：train_start = train_end 前 6 个日历月
  uv run --project . python -m scripts.research.walkforward_train --all \
      --train_protocol half_year --out-root logs/walkforward_d0

训练窗协议（``--train_protocol``）：
  expanding（默认）  2013-01-01 膨胀到 train_end，历史口径，不破坏既有结果；
  half_year          每折 train_end 往前 6 个完整日历月（F1=2020-10~2021-03），
                     协议名与实际 train_start 写入 run_identity.json。

折集（``--fold-set``）：
  d0（默认）  历史 D0 折表（``walkforward_folds``），行为与既有完全一致；
  v2          ``walkforward_folds_v2`` 折表（10 折）。``expanding`` 下训练窗均
              2015-07-01 起（历史身份）；``half_year`` 下按同一 ``half_year_train_start``
              派生半年训练窗，``val``/``test`` 与 expanding 逐位相同。

性能可选项（默认全关，开启与否记录在 run_identity.json）：
  --loss_on_device  criterion 搬到训练设备，消除每步损失计算的 D2H/H2D 往返；
                    单步 loss 与 CPU 路径逐位一致（见 apply_loss_device）。
  --batch_size N    提高单步吞吐（模型 launch-bound，256→1024 实测 GPU util 36%→76%）；
                    改变训练动力学，lr 需按 linear scaling rule 相应调整，与既有结果不可比。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import train as train_entry
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON
from config.defaults import DEFAULT_CENTERS, make_default_config
from data.dataset import ParquetDataset
from data.labels import rank_ic
from data.reader import PAST_ONLY_CONTEXT_MEMBERSHIP
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES
from scripts.research.protocol_identity import (
    assert_out_root_writable,
    assert_run_dir_identity,
)
from scripts.research.walkforward_folds import (
    TRAIN_PROTOCOLS,
    Fold,
    fold_for_protocol,
    folds_for_protocol,
    get_fold,
    validate_folds,
)
from scripts.research.walkforward_folds_v2 import (
    folds_v2_for_protocol,
    get_fold_v2_for_protocol,
    validate_folds_v2_for_protocol,
)
from scripts.research.walkforward_sample_counts import RISK_MIN_WINDOWS
from training import checkpoint as ckpt_io
from training.batch import _compute_loss, _unpack_batch, _unpack_outputs
from training.factory import build_criterion, build_model, build_optimizer_scheduler

__all__ = ["apply_loss_device", "build_fold_args", "train_fold"]

CENTERS = np.asarray(DEFAULT_CENTERS, dtype=np.float64)
DEFAULT_PARQUET = train_entry.config["PARQUET_PATH"]
FINANCIAL_FEATURES = frozenset({"gross_margin", "net_margin", "roe", "roa", "debt_to_equity"})
# RankIC 逐日截面最小样本数：低于此值的日子跳过（退化截面 RankIC 无意义）。
MIN_CROSS_SECTION = 30
# 预注册 §3.1：每股票训练窗口均匀下采样上限（纯算力约束；None = 全量）。
# 全量 9.2M 窗口约 56 分钟/epoch，8 折不可行；250 窗口/股 → 约 1.3M，时序覆盖不变。
DEFAULT_MAX_WINDOWS_PER_CODE: int | None = 250
# 折集默认产物根：d0 保持既有目录，v2 用独立目录，避免两套协议产物混放。
DEFAULT_OUT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "d0": "logs/walkforward",
    "v2": "logs/walkforward_v2",
}
# 半年协议下的 v2 产物根：与 expanding 的 ``logs/walkforward_v2`` 完全隔离，
# 避免两套训练窗产物混放或误读（d0 默认目录不随协议变化，保持既有行为）。
HALF_YEAR_OUT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "v2": "logs/walkforward_v2_halfyear",
}


def resolve_out_root(fold_set: str, protocol: str, out_root: str | None = None) -> str:
    """按折集 + 训练协议解析产物根：显式 ``out_root`` 优先，否则用折集默认。

    只有 ``v2`` + ``half_year`` 走独立目录；``d0`` 与 ``v2`` + ``expanding``
    保持原默认值（行为零漂移）。
    """
    if out_root:
        return out_root
    if protocol == "half_year" and fold_set in HALF_YEAR_OUT_ROOT_BY_FOLD_SET:
        return HALF_YEAR_OUT_ROOT_BY_FOLD_SET[fold_set]
    return DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="滚动验证按折训练（早停=val RankIC）")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", default=None, help="单折，如 F5")
    group.add_argument("--all", action="store_true", help="依次训练全部 10 折")
    p.add_argument("--seed", type=int, default=42, help="全局随机种子（预注册主跑 42）")
    p.add_argument("--patience", type=int, default=5, help="早停 patience（预注册 5）")
    p.add_argument("--epochs", type=int, default=50, help="max_epochs（预注册 50）")
    p.add_argument("--parquet", default=DEFAULT_PARQUET, help="训练 parquet 路径")
    p.add_argument("--out-root", default=None,
                   help="产物根目录；默认按折集 + 协议取（d0=logs/walkforward，"
                        "v2=logs/walkforward_v2，v2+half_year=logs/walkforward_v2_halfyear），"
                        "避免不同折集/协议产物混在同一目录")
    p.add_argument("--no-financial-features", action="store_true",
                   help="F71 开发对照，移除财报 raw 和对应 cs 列，须指定独立 --out-root")
    p.add_argument("--context-membership", choices=[PAST_ONLY_CONTEXT_MEMBERSHIP],
                   help="按历史成员构造预热截面，须使用 seq_len=60 和 --no_cache")
    p.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                   help="训练窗协议：expanding=2013-01-01 膨胀（默认，历史口径）；"
                        "half_year=train_end 前 6 个日历月（NEXT_EXPERIMENT_PLAN §8.1）")
    p.add_argument("--fold-set", choices=("d0", "v2"), default="d0",
                   help="折集：d0=历史 D0 折表（默认）；v2=新一代 10 折（expanding 起点 2015-07-01，"
                        "half_year 为半年训练窗）")
    p.add_argument("--run-suffix", default=None, help="run 目录后缀，默认 _s<seed>")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    p.add_argument("--max_codes", type=int, default=None, help="调试：仅取前 N 只股票")
    p.add_argument("--max_windows_per_code", type=int, default=DEFAULT_MAX_WINDOWS_PER_CODE,
                   help=f"每股训练窗口均匀下采样上限（预注册 §3.1，默认 {DEFAULT_MAX_WINDOWS_PER_CODE}；"
                        "传 0 表示不限=全量，约 56 分钟/epoch）")
    p.add_argument("--batch_size", type=int, default=256, help="batch（预注册 256）")
    p.add_argument("--lr", type=float, default=3e-4, help="AdamW lr（预注册 3e-4）")
    p.add_argument("--early_stop_metric", choices=["rank_ic", "val_loss"], default="rank_ic",
                   help="早停指标；val_loss 为降级口径，须在报告声明")
    p.add_argument("--label_mode", choices=["excess", "absolute"], default="excess",
                   help="训练标签口径：excess=截面超额（v2 预注册默认）；absolute=绝对收益"
                        "（仅 beta 诊断实验变体 B 显式使用，不改变 excess 路径行为）")
    p.add_argument("--no_cache", action="store_true", help="关闭 feature memmap 缓存")
    p.add_argument("--cache_dir", default=None, help="缓存根目录")
    p.add_argument("--rebuild_cache", action="store_true", help="强制重建缓存")
    p.add_argument("--loss_on_device", action="store_true",
                   help="把 criterion 搬到训练设备（EMDLoss label_smoothing 的 smooth_weights "
                        "默认留 CPU，每步 one-hot 会 D2H→CPU matmul→H2D 两次同步）；"
                        "同 dtype 同算子，单步 loss 与 CPU 路径逐位一致")
    p.add_argument("--prefetch_factor", type=int, default=None,
                   help="DataLoader 每 worker 预取批数（默认 None=PyTorch 的 2）；"
                        "调低到 1 可省每 worker 1 个 batch 常驻内存")
    p.add_argument("--cudnn_benchmark", action="store_true",
                   help="设 cudnn.benchmark=True（输入尺寸固定时自动选最快卷积算法）；"
                        "会关闭 deterministic，同种子不再逐位可复现")
    p.add_argument("--d_model", type=int, default=None,
                   help="模型层参单点扰动：覆盖 CNNTransformerConfig.d_model（缺省沿用默认 256）")
    p.add_argument("--num_encoder_layers", type=int, default=None,
                   help="模型层参单点扰动：覆盖 CNNTransformerConfig.num_encoder_layers（默认 4）")
    p.add_argument("--dropout_rate", type=float, default=None,
                   help="模型层参单点扰动：覆盖 CNNTransformerConfig.dropout_rate（默认 0.3）")
    p.add_argument("--dry-run", action="store_true", help="只打印配置与样本数估计，不训练")
    p.add_argument("extra", nargs="*", help="其余参数透传给 train.parse_args")
    return p


def apply_model_overrides(cfg: dict, *, d_model: int | None = None,
                          num_encoder_layers: int | None = None,
                          dropout_rate: float | None = None) -> dict:
    """把显式给出的模型层参写入 ``cfg["CNNTransformerConfig"]``，返回实际生效的覆盖项。

    只覆盖非 None 的项，未指定的层参保持 ``config/defaults.py`` 默认值；
    返回 dict 用于写入 ``run_identity.json``（哪一项被扰动必须可追溯）。
    """
    overrides: dict[str, float | int] = {}
    targets = (("d_model", d_model), ("num_encoder_layers", num_encoder_layers),
               ("dropout_rate", dropout_rate))
    for key, value in targets:
        if value is None:
            continue
        cfg["CNNTransformerConfig"][key] = value
        overrides[key] = value
    return overrides


def _parse(argv: list[str] | None) -> tuple[argparse.Namespace, argparse.Namespace]:
    """拆成 (本脚本参数, train.parse_args 参数)。"""
    ours, rest = _build_parser().parse_known_args(argv)
    extra = list(rest) + list(ours.extra)
    if "--parquet" not in extra:
        extra = ["--parquet", ours.parquet, *extra]
    base = train_entry.parse_args(extra)
    return ours, base


def build_fold_args(base: argparse.Namespace, fold: Fold, *, seed: int, patience: int,
                    epochs: int, lr: float, batch_size: int, num_workers: int,
                    max_codes: int | None = None,
                    max_windows_per_code: int | None = DEFAULT_MAX_WINDOWS_PER_CODE,
                    label_mode: str = "excess",
                    no_financial_features: bool = False) -> argparse.Namespace:
    """在 train 参数基础上写死单折窗口与预注册超参（生产口径）。

    ``label_mode`` 缺省 ``excess``（v2 预注册口径）；仅诊断实验显式传 ``absolute``。
    """
    args = argparse.Namespace(**vars(base))
    args.train_start = fold.train_start
    args.train_end = fold.train_end
    args.val_start = fold.val_start
    args.val_end = fold.val_end
    # TEST 窗刻意不下传：训练栈拿不到 test 日期，物理上不可能误用。
    args.test_start = None
    args.test_end = None
    args.seed = seed
    args.patience = patience
    args.epochs = epochs
    args.lr = lr
    args.batch_size = batch_size
    args.num_workers = num_workers
    args.max_codes = max_codes
    # 预注册 §3.1：每股票均匀下采样到该窗口数（纯算力约束，不改变时序覆盖）。
    args.max_windows_per_code = max_windows_per_code
    args.normalize = "relative"
    args.rolling_scope = "e5"
    args.label_mode = label_mode
    args.scheduler = "CosineWarmup"
    args.warmup_epochs = 3
    args.cs_rank = True
    args.mkt_factors = True
    args.feature_cols = None
    args.featurenum = None
    if no_financial_features:
        args.feature_cols = [col for col in APPROVED_RAW_FEATURES if col not in FINANCIAL_FEATURES]
        args.cs_rank_features = [col for col in DEFAULT_CS_RANK_FEATURES if col not in FINANCIAL_FEATURES]
        args.mkt_factor_list = None
        args.featurenum = 71
    args.smoke = False
    args.no_val = False
    args.dual_head = False
    args.pure_reg = False
    args.gate_head = False
    args.sample_weight = False
    return args


def apply_loss_device(criterion, device: str, enabled: bool):
    """``--loss_on_device``：把 criterion 搬到训练设备（性能项，默认关）。

    EMDLoss 的 ``smooth_weights`` buffer 默认留 CPU；label_smoothing=True 时每步
    forward 会把 GPU 上的 one-hot ``.to(CPU)`` 做 matmul 再 ``.to(GPU)``，引入两次
    设备间同步。开启后损失计算全程在 GPU：同 dtype 同算子，单步 loss 与 CPU 路径
    逐位一致（实测探针 abs_diff=0），仅浮点 GEMM 后端不同。device=cpu 时无操作。
    """
    if enabled and device != "cpu":
        return criterion.to(device)
    return criterion


def _val_targets(dataset: ParquetDataset) -> tuple[np.ndarray, np.ndarray]:
    """按 ``dataset.index`` 顺序取每个窗口的 (决策日, 真实 future_ret)。

    标签日位置 = ``s + seq_len - 1``（与 ``ParquetDataset.__getitem__`` 同口径）；
    收益取 ``groups[code]["future_ret"]``（label_mode=excess 时即截面超额）。
    """
    seq_len = dataset.config.seq_len
    dates = np.empty(len(dataset.index), dtype="datetime64[ns]")
    rets = np.empty(len(dataset.index), dtype=np.float64)
    for i, (code, start) in enumerate(dataset.index):
        group = dataset.groups[code]
        label_pos = start + seq_len - 1
        dates[i] = np.datetime64(group["kline_time"][label_pos])
        rets[i] = float(group["future_ret"][label_pos])
    return dates, rets


def _daily_rank_ic(dates: np.ndarray, scores: np.ndarray, rets: np.ndarray,
                   min_size: int = MIN_CROSS_SECTION) -> tuple[float, int]:
    """逐日截面 RankIC 的日均值；返回 (mean_ic, 有效天数)。"""
    daily: list[float] = []
    for day in np.unique(dates):
        mask = (dates == day) & np.isfinite(scores) & np.isfinite(rets)
        if int(mask.sum()) < min_size:
            continue
        daily.append(rank_ic(scores[mask], rets[mask]))
    if not daily:
        return float("nan"), 0
    return float(np.mean(daily)), len(daily)


@torch.no_grad()
def _validate(model: torch.nn.Module, loader, criterion, device: str,
              dates: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    """一次 val 前向：返回 (val_loss, val_accuracy, RankIC, 有效截面天数)。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    offset = 0
    exp_ret = np.full(len(dates), np.nan, dtype=np.float64)
    for batch in loader:
        data, labels, y_ret, _sw, _gate = _unpack_batch(batch)
        data, labels = data.to(device), labels.to(device)
        y_ret_dev = y_ret.to(device) if y_ret is not None else None
        logits, ret_pred, _gate_pred = _unpack_outputs(model(data))
        loss = _compute_loss(criterion, logits, ret_pred, labels, y_ret_dev)
        n = int(data.size(0))
        total_loss += float(loss.item()) * n
        _, preds = torch.max(logits, 1)
        correct += int((preds == labels).sum().item())
        total += n
        probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
        exp_ret[offset: offset + n] = probs @ CENTERS
        offset += n
    if offset != len(dates):
        raise RuntimeError(f"验证样本数不匹配: loader={offset} vs index={len(dates)}")
    ic, ndays = _daily_rank_ic(dates, exp_ret, rets)
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1),
            "rank_ic": ic, "ic_days": ndays, "n": total}


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_safe),
                    encoding="utf-8")


def _file_identity(path: str) -> dict:
    stat = os.stat(path)
    import pyarrow.parquet as pq

    return {"path": os.path.realpath(path), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "row_count": pq.ParquetFile(path).metadata.num_rows}


def _git_head() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _estimate_windows(parquet_path: str, seq_len: int, horizon: int) -> dict:
    """dry-run 样本数估计：只读 code 列统计每股行数，按可用窗口上限估算。

    估算口径（**上界**）：每股窗口数 ≈ max(0, 行数 − seq_len − horizon)；
    实际还要再扣 ``is_trading=False`` 行与 context 行，真实值只会更小。
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["code"])
    counts = table.column("code").to_pandas().value_counts()
    per_code = counts.to_numpy()
    usable = np.maximum(per_code - seq_len - horizon, 0)
    return {"parquet_rows": int(table.num_rows), "n_codes": int(len(per_code)),
            "windows_upper_bound": int(usable.sum()),
            "windows_per_code_median": float(np.median(usable)) if len(usable) else 0.0}


def _setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("walkforward_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(run_dir / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    return logger


def train_fold(fold: Fold, base_args: argparse.Namespace, opts: argparse.Namespace) -> Path | None:
    """训练单折；返回产物目录（dry-run 返回 None）。

    ``fold`` 须已按 ``opts.fold_set`` / ``opts.train_protocol`` 派生（见 ``main``），
    此处只做一致性断言，避免「协议名/折集与窗口不符」的身份污染。
    """
    protocol = getattr(opts, "train_protocol", "expanding")
    fold_set = getattr(opts, "fold_set", "d0")
    if fold_set == "v2":
        # v2 折表按协议派生：expanding 原样返回，half_year 只改 train_start。
        expected = get_fold_v2_for_protocol(fold.name, protocol)
    else:
        expected = fold_for_protocol(get_fold(fold.name), protocol)
    if expected != fold:
        raise ValueError(
            f"{fold.name}: 折窗口与集合 {fold_set} / 协议 {protocol} 不符（期望 train_start="
            f"{expected.train_start}，实际 {fold.train_start}）")
    suffix = opts.run_suffix if opts.run_suffix is not None else f"_s{opts.seed}"
    # --out-root 缺省时按折集 + 协议取默认目录（d0 / v2+expanding 保持原值）。
    out_root = resolve_out_root(fold_set, protocol, opts.out_root)
    run_dir = Path(out_root) / fold.name / f"run{suffix}"
    no_financial_features = getattr(opts, "no_financial_features", False)
    membership = getattr(opts, "context_membership", None)
    isolated_output = no_financial_features or membership is not None
    if isolated_output:
        default_root = Path(resolve_out_root(fold_set, protocol, None))
        if not opts.out_root or Path(out_root).resolve() == default_root.resolve():
            raise ValueError("F71 或 past_only_v1 须显式指定独立 --out-root")
        if run_dir.exists() or run_dir.is_symlink():
            raise ValueError(f"拒绝覆盖现有运行目录: {run_dir}，请选择新的运行目录")
    # 写路径身份保护：任何写入之前先核对目录既有身份，拒绝跨协议覆写与无身份目录。
    # d0 的 half_year 与 expanding 共用 logs/walkforward（历史现状、产物自带身份），
    # 故只有 v2 传自己的 expanding 默认根，交给 run 目录身份保护兜底。
    assert_out_root_writable(
        out_root, protocol,
        expanding_root=(DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]
                        if fold_set == "v2" else None))
    assert_run_dir_identity(run_dir, protocol, fold_set=fold_set)

    # 0 = 不限（全量窗口），与 ParquetDataConfig 的 None 语义对齐。
    windows_cap = None if not opts.max_windows_per_code else int(opts.max_windows_per_code)
    args = build_fold_args(base_args, fold, seed=opts.seed, patience=opts.patience,
                           epochs=opts.epochs, lr=opts.lr, batch_size=opts.batch_size,
                           num_workers=opts.num_workers, max_codes=opts.max_codes,
                           max_windows_per_code=windows_cap,
                           label_mode=getattr(opts, "label_mode", "excess"),
                           no_financial_features=no_financial_features)

    cfg = make_default_config()
    train_entry.apply_args_to_config(cfg, args)
    if membership is not None:
        cfg["CONTEXT_MEMBERSHIP"] = membership
    cfg["CNNTransformerConfig"]["seq_len"] = cfg["SEQ_LEN"]
    model_overrides = apply_model_overrides(
        cfg,
        d_model=getattr(opts, "d_model", None),
        num_encoder_layers=getattr(opts, "num_encoder_layers", None),
        dropout_rate=getattr(opts, "dropout_rate", None),
    )
    cfg["CACHE_ENABLED"] = not opts.no_cache
    cfg["CACHE_DIR"] = opts.cache_dir
    cfg["REBUILD_CACHE"] = opts.rebuild_cache
    cfg["PREFETCH_FACTOR"] = opts.prefetch_factor
    cfg["run_log_dir"] = str(run_dir)
    cfg["TEST_START"] = None
    cfg["TEST_END"] = None
    parquet_cfg = train_entry.build_parquet_data_config(cfg)

    print("=" * 78)
    print(f"[{fold.name}] fold_set={fold_set} protocol={protocol} train "
          f"{fold.train_start}~{fold.train_end} | "
          f"val {fold.val_start}~{fold.val_end} | test {fold.test_start}~{fold.test_end}（不读取）")
    print(f"  seed={opts.seed} patience={opts.patience} epochs={opts.epochs} "
          f"early_stop={opts.early_stop_metric} batch={opts.batch_size} lr={opts.lr} "
          f"loss_on_device={opts.loss_on_device}")
    print(f"  normalize={cfg['NORMALIZE']} label_mode={cfg['LABEL_MODE']} "
          f"cs_rank={cfg['CS_RANK']} mkt_factors={cfg['MKT_FACTORS']} "
          f"cache={cfg['CACHE_ENABLED']} run_dir={run_dir}")
    if model_overrides:
        print(f"  model_overrides={model_overrides} "
              f"(d_model={cfg['CNNTransformerConfig']['d_model']}, "
              f"layers={cfg['CNNTransformerConfig']['num_encoder_layers']}, "
              f"dropout={cfg['CNNTransformerConfig']['dropout_rate']})")
    print("=" * 78)

    if opts.dry_run:
        from scripts.research.walkforward_sample_counts import count_windows

        measured = count_windows(
            cfg["PARQUET_PATH"], train_start=fold.train_start, train_end=fold.train_end,
            seq_len=cfg["SEQ_LEN"], horizon=cfg["HORIZON"],
            max_windows_per_code=windows_cap)
        print(f"[dry-run {fold.name}] 实测训练窗口: "
              f"下采样前 {measured['windows_before_downsample']:,} → "
              f"下采样后 {measured['windows_after_downsample']:,} "
              f"(cap={windows_cap}, 触发={measured['downsample_triggered']}, "
              f"达上限股数={measured['codes_at_cap']}), "
              f"每股均值(前)={measured['windows_per_code_mean_before']:.1f}, "
              f"保留股票={measured['n_codes']}, 跳过={measured['skipped_codes']}")
        if measured["risk_low_sample"]:
            print(f"[dry-run {fold.name}][WARNING] 下采样后窗口 "
                  f"{measured['windows_after_downsample']:,} < "
                  f"{RISK_MIN_WINDOWS:,}，样本量不足以支撑本次训练，需显式确认后再跑")
        return None

    if isolated_output:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"运行目录已存在: {run_dir}，请选择新的运行目录") from exc
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logging(run_dir)
    train_entry.set_all_seeds(opts.seed)
    train_entry.apply_cudnn_settings(opts.cudnn_benchmark)

    train_loader, val_loader, scaler_stats = ParquetDataset.create_dataloaders(
        parquet_cfg,
        train_start=cfg["TRAIN_START"],
        train_end=cfg["TRAIN_END"],
        val_start=cfg["VAL_START"],
        val_end=cfg["VAL_END"],
        scaler_path=cfg["SCALER_PATH"],
    )
    if val_loader is None:
        raise ValueError("滚动验证必须有验证集")
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(f"{fold.name}: 训练集/验证集为空（train={len(train_dataset)} "
                         f"val={len(val_dataset)}）")

    actual_featurenum = train_entry.resolve_featurenum(args.featurenum, train_dataset.num_features)
    metadata = train_entry.build_preprocessing_metadata(
        cfg["NORMALIZE"], scaler_stats, train_dataset.feature_cols, actual_featurenum,
        cfg["SEQ_LEN"], cfg["CNNTransformerConfig"]["num_classes"], seed=opts.seed,
        feature_cols_out=train_dataset.feature_cols_out,
    )
    if cfg["CS_RANK"]:
        metadata["cs_rank"] = True
        metadata["cs_rank_features"] = list(train_dataset.cs_rank_features)
    if cfg["MKT_FACTORS"]:
        metadata["mkt_factors"] = True
        metadata["mkt_factor_list"] = list(train_dataset.mkt_factor_features)
    if "CONTEXT_MEMBERSHIP" in cfg:
        metadata["context_membership"] = parquet_cfg.context_membership
    cfg["preprocessing"] = metadata
    cfg["CNNTransformerConfig"]["featurenum"] = actual_featurenum
    log_config = {k: _json_safe(v) for k, v in cfg.items()}
    _write_json(run_dir / "config.json", log_config)

    logger.info("训练集样本数: %d, 验证集样本数: %d, featurenum=%d",
                len(train_dataset), len(val_dataset), actual_featurenum)

    model, model_cfg = build_model(cfg, actual_featurenum=actual_featurenum)
    criterion = build_criterion(cfg)
    device = cfg["DEVICE"]
    criterion = apply_loss_device(criterion, device, opts.loss_on_device)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg)
    logger.info("模型: featurenum=%d seq_len=%d classes=%d params=%d device=%s",
                model_cfg.featurenum, model_cfg.seq_len, model_cfg.num_classes,
                sum(p.numel() for p in model.parameters()), device)

    val_dates, val_rets = _val_targets(val_dataset)
    logger.info("验证集标签日数: %d（RankIC 逐日截面下限 %d）",
                len(np.unique(val_dates)), MIN_CROSS_SECTION)

    best_path = run_dir / "best_model.pth"
    best_score = -np.inf
    best_epoch = -1
    stale = 0
    history: list[dict] = []
    early_stop_metric = opts.early_stop_metric
    # 降级标记：预注册 §3 允许在 RankIC 不可用（验证截面全小于下限）时回退 val loss，
    # 但必须在产物与报告里显式声明，不得静默。指标在第 1 个 epoch 后一次性定档，
    # 之后不再切换（避免「前半用 RankIC、后半用 loss」的不可比混合口径）。
    degraded = False
    resolved_metric = early_stop_metric
    for epoch in range(opts.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for batch in train_loader:
            data, labels, y_ret, sample_weight, _gate_labels = _unpack_batch(batch)
            data, labels = data.to(device), labels.to(device)
            y_ret = y_ret.to(device) if y_ret is not None else None
            sample_weight = sample_weight.to(device) if sample_weight is not None else None
            optimizer.zero_grad()
            logits, ret_pred, _gate = _unpack_outputs(model(data))
            loss = _compute_loss(criterion, logits, ret_pred, labels, y_ret,
                                 sample_weight=sample_weight)
            loss.backward()
            optimizer.step()
            n = int(data.size(0))
            train_loss += float(loss.item()) * n
            _, preds = torch.max(logits, 1)
            train_correct += int((preds == labels).sum().item())
            train_total += n

        train_loss /= max(train_total, 1)
        val_res = _validate(model, val_loader, criterion, device, val_dates, val_rets)
        lr_now = optimizer.param_groups[0]["lr"]
        if epoch == 0 and early_stop_metric == "rank_ic":
            usable = bool(np.isfinite(val_res["rank_ic"]) and val_res["ic_days"] > 0)
            if not usable:
                degraded = True
                resolved_metric = "val_loss"
                logger.warning("验证截面不足（%d 天有效），RankIC 不可用 → 早停降级为 val_loss",
                               val_res["ic_days"])
        score = val_res["rank_ic"] if resolved_metric == "rank_ic" else -val_res["loss"]
        record = {"epoch": epoch + 1, "train_loss": train_loss,
                  "train_acc": train_correct / max(train_total, 1),
                  "val_loss": val_res["loss"], "val_acc": val_res["accuracy"],
                  "val_rank_ic": val_res["rank_ic"], "val_ic_days": val_res["ic_days"],
                  "lr": lr_now, "score": score}
        history.append(record)
        logger.info("epoch %d/%d train_loss=%.5f val_loss=%.5f val_acc=%.4f "
                    "val_rank_ic=%.4f(days=%d) lr=%.2e", epoch + 1, opts.epochs, train_loss,
                    val_res["loss"], val_res["accuracy"], val_res["rank_ic"],
                    val_res["ic_days"], lr_now)

        improved = bool(np.isfinite(score) and score > best_score + 1e-6)
        if improved:
            best_score = score
            best_epoch = epoch + 1
            stale = 0
            ckpt_io.save_checkpoint(str(best_path), model, optimizer, scheduler, epoch=epoch,
                                    config=log_config)
            logger.info("  ↑ 最佳模型已更新（score=%.6f）→ %s", score, best_path)
        else:
            stale += 1
            logger.info("  未改善 %d/%d", stale, opts.patience)
            if stale >= opts.patience:
                logger.info("早停触发（metric=%s, best_epoch=%d, score=%.6f）",
                            resolved_metric, best_epoch, best_score)
                scheduler.step()
                break

        if scheduler is not None:
            scheduler.step()

    if best_epoch <= 0:
        logger.error("本轮没有任何 epoch 改善（score 全为非有限值），best_model.pth 未生成")
    _write_json(run_dir / "epoch_metrics.json",
                {"metric": resolved_metric, "requested_metric": early_stop_metric,
                 "degraded": degraded, "best_epoch": best_epoch,
                 "best_score": None if not np.isfinite(best_score) else best_score,
                 "epochs_run": len(history), "history": history})

    identity = {
        "fold": fold.as_dict(),
        "fold_set": fold_set,
        "train_protocol": protocol,
        "train_window": {"start": fold.train_start, "end": fold.train_end},
        "val_window": {"start": fold.val_start, "end": fold.val_end},
        "test_window": {"start": fold.test_start, "end": fold.test_end, "read": False},
        "seed": opts.seed,
        "patience": opts.patience,
        "epochs": opts.epochs,
        "loss_on_device": opts.loss_on_device,
        "prefetch_factor": opts.prefetch_factor,
        "cudnn_benchmark": opts.cudnn_benchmark,
        "early_stop_metric": resolved_metric,
        "early_stop_metric_requested": early_stop_metric,
        "early_stop_degraded": degraded,
        "best_epoch": best_epoch,
        "best_score": None if not np.isfinite(best_score) else best_score,
        "parquet": _file_identity(cfg["PARQUET_PATH"]),
        "predicted_horizon": PREDICTED_HORIZON,
        "label_mode": cfg["LABEL_MODE"],
        "normalize": cfg["NORMALIZE"],
        "seq_len": cfg["SEQ_LEN"],
        "featurenum": actual_featurenum,
        "model_overrides": model_overrides,
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "cache_enabled": cfg["CACHE_ENABLED"],
        "cache_dir": cfg["CACHE_DIR"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_head": _git_head(),
        "train_script_sha256": _script_sha256(),
    }
    if "CONTEXT_MEMBERSHIP" in cfg:
        identity["context_membership"] = parquet_cfg.context_membership
    _write_json(run_dir / "run_identity.json", identity)
    logger.info("训练完成: %s（best_epoch=%d）", run_dir, best_epoch)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    opts, base_args = _parse(argv)
    fold_set = getattr(opts, "fold_set", "d0")
    protocol = opts.train_protocol
    if fold_set == "v2":
        validate_folds_v2_for_protocol(folds_v2_for_protocol(protocol), protocol=protocol)
        if opts.all:
            folds = list(folds_v2_for_protocol(protocol))
        else:
            folds = [get_fold_v2_for_protocol(opts.fold, protocol)]
    else:
        validate_folds()
        if protocol != "expanding":
            validate_folds(folds_for_protocol(protocol), protocol=protocol)
        if opts.all:
            folds = list(folds_for_protocol(protocol))
        else:
            folds = [fold_for_protocol(get_fold(opts.fold), protocol)]
    if opts.all and opts.dry_run:
        print(f"[dry-run] fold_set={fold_set} protocol={protocol}，将依次处理 "
              f"{len(folds)} 折: {[f.name for f in folds]}")
    for fold in folds:
        train_fold(fold, base_args, opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
