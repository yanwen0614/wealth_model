"""Parquet 直通训练入口：quant 最新因子数据 -> CNNTransformer -> EMDLoss

链路（新默认 F=80，CS_RANK+MKT_FACTORS 默认开）：
  data/test/train_data/train_data_v1_F60_*.parquet (52 raw特征+1 shared G9 mask+16 cs_rank+11 mkt_factors=F=80, 11M行)
    -> ParquetDataset (is_trading过滤, future_ret=open[t+6]/open[t+1]-1 52类, per-code分组归一化)
    -> CNNTransformer (featurenum=80, seq_len=60)
    -> EMDLoss (有序分类) + CosineWarmup LR scheduler
    -> Trainer (早停 + 调度)

改进（2026-10-24）：
  默认 CS_RANK=True（16 个截面排名特征，提升 RankIC）
  默认 MKT_FACTORS=True（11 个市场因子，提升跨时间稳定性）
  默认 scheduler=CosineWarmup（3 epoch warmup → 余弦退火，稳定训练）
  V1 诊断：Real CNN RankIC 从 0.0285 → 预期提升
  关闭：--no-cs_rank --no-mkt-factors --scheduler ReduceLROnPlateau

使用：
  uv run --project . python train.py --max_codes 20 --epochs 2 --batch_size 256
  uv run --project . python train.py --train_start 2013-01-01 --train_end 2023-12-31 --val_start 2024-01-01 --val_end 2025-12-31

历史说明：旧 main2.py 的 NPZ 训练链路已删除；本脚本使用 parquet、F=53（旧默认）和 future 5d open-open 标签。
F=45 仅代表旧特征/历史 checkpoint，不属于当前训练契约。
"""
import argparse
import json
import logging
import os
import random
import sys
from typing import Any, cast

import numpy as np
import torch

from config.defaults import make_default_config
from data.dataset import ParquetDataConfig, ParquetDataset, _RollingDatasetState
from data.feature_cache import resolve_cache_root
from data.reader import LEGACY_CONTEXT_MEMBERSHIP, PAST_ONLY_CONTEXT_MEMBERSHIP
from log_manager import LoggerManager
from training import Trainer, load_model_state
from training.factory import build_criterion, build_model, build_optimizer_scheduler
from training.preprocessing import ROLLING_SCOPES
from training.preprocessing import configure_preprocessing as _configure_preprocessing
from training.sealed_eval import (
    SEALED_MANIFEST_FILENAME,
    SealedEvalError,
    create_sealed_manifest,
    guard_sealed,
)
from visualization import Visualizer

config = make_default_config()


def set_all_seeds(seed: int):
    """设置所有随机种子，确保可复现（random/numpy/torch/cuda）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply_cudnn_settings(benchmark: bool) -> None:
    """--cudnn_benchmark：输入尺寸固定（seq_len/F/batch 恒定）时自动选最快卷积算法。

    ``set_all_seeds`` 恒置 ``deterministic=True, benchmark=False``（可复现优先）；本开关
    显式覆盖为 ``deterministic=False, benchmark=True``。两者互斥：benchmark 会选非确定性
    算法，同种子不再逐位可复现，故默认关且必须显式 opt-in。
    """
    if benchmark:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def configure_preprocessing(config: dict, normalize: str, rolling_scope: str = "e5") -> None:
    """Apply the explicit preprocessing choice and isolate its artifacts.

    唯一实现见 `training.preprocessing.configure_preprocessing`（T08 收敛）；
    本函数为兼容 thin wrapper（主链路 `retail=False`），旧导入路径可用。
    """
    _configure_preprocessing(config, normalize, rolling_scope)


def resolve_featurenum(requested: int | None, actual: int) -> int:
    """实测维度为唯一事实源：requested 缺省取实测，显式值与实测不符则报错。"""
    if requested is not None and requested != actual:
        raise ValueError(f"--featurenum 与实测维度不符: requested={requested} actual={actual}")
    return actual


def load_rolling_state(path: str, expected_scope: str | None = None) -> _RollingDatasetState:
    """加载 rolling preprocessing state，异 scope 直接拒绝（不做静默复用）。

    scope 校验复用 T02 `_RollingDatasetState.validate` 的 scope 参数语义：
    state 自带 scope 必须 == 请求 scope，否则抛 ValueError。
    """
    state = _RollingDatasetState.load(path)
    if expected_scope is not None and state.normalizer.config.scope != expected_scope:
        raise ValueError(
            f"rolling scope 不匹配：state={state.normalizer.config.scope!r} vs 请求={expected_scope!r}"
        )
    return state


def build_preprocessing_metadata(
    mode: str,
    preprocessing_state,
    feature_cols: list[str],
    featurenum: int,
    seq_len: int,
    num_classes: int,
    scope: str | None = None,
    seed: int | None = None,
    feature_cols_out: list[str] | None = None,
) -> dict:
    """Build JSON-safe run metadata for checkpoint self-description (featurenum 实测派生)。"""
    output_cols = list(feature_cols if feature_cols_out is None else feature_cols_out)
    metadata: dict = {
        "mode": mode,
        "featurenum": featurenum,
        "seq_len": seq_len,
        "num_classes": num_classes,
        "feature_cols": list(feature_cols),
        "feature_cols_out": output_cols,
    }
    if seed is not None:
        metadata["seed"] = seed
    if mode == "rolling":
        if not isinstance(preprocessing_state, _RollingDatasetState):
            raise TypeError("rolling metadata 缺少 RollingDatasetState")
        if feature_cols != preprocessing_state.feature_cols:
            raise ValueError("rolling metadata feature schema 不匹配")
        state_scope = preprocessing_state.normalizer.config.scope
        if scope is not None and state_scope != scope:
            raise ValueError(f"rolling scope 不匹配：state={state_scope!r} vs 请求={scope!r}")
        metadata["scope"] = state_scope
        metadata["digest"] = preprocessing_state.normalizer.transform_config_digest()
        metadata["identity"] = preprocessing_state.identity_hash
        metadata["schema_manifest"] = preprocessing_state.schema_manifest
        metadata["schema_identity"] = preprocessing_state.identity_hash
    return metadata


def parse_args(argv: list[str] | None = None, *, retail: bool = False):
    """CLI 解析；retail=True 取零售默认值（供 train_retail thin wrapper 复用，零行为漂移）。"""
    p = argparse.ArgumentParser(description="Parquet 直通训练")
    p.add_argument("--bound_supervised_init", action="store_true", default=False,
                   help="显式同进程 fresh 双角色绑定监督初始化（不支持目录恢复）")
    p.add_argument("--bound_run_spec", type=str, default=None,
                   help="绑定初始化的显式 JSON source/splits/budgets/model 参数")
    p.add_argument("--parquet", type=str, default=config['PARQUET_PATH'], help="parquet 路径")
    p.add_argument("--train_start", type=str, default=config['TRAIN_START'])
    p.add_argument("--train_end", type=str, default=config['TRAIN_END'])
    p.add_argument("--val_start", type=str, default=config['VAL_START'])
    p.add_argument("--val_end", type=str, default=config['VAL_END'])
    p.add_argument("--test_start", type=str, default=config['TEST_START'])
    p.add_argument("--test_end", type=str, default=config['TEST_END'])
    p.add_argument("--seq_len", type=int, default=config['SEQ_LEN'])
    p.add_argument("--horizon", type=int, default=config['HORIZON'])
    p.add_argument("--batch_size", type=int, default=config['BATCH_SIZE'])
    p.add_argument("--num_workers", type=int, default=config['NUM_WORKERS'])
    p.add_argument("--epochs", type=int, default=config['EPOCHS'])
    p.add_argument("--patience", type=int, default=config['PATIENCE'], help="早停耐心轮数")
    p.add_argument("--lr", type=float, default=config['LEARNING_RATE'])
    p.add_argument("--max_codes", type=int, default=None, help="调试：仅取前 N 只股票")
    p.add_argument("--max_windows_per_code", type=int, default=None)
    p.add_argument("--no_val", action="store_true", help="不使用验证集")
    p.add_argument("--smoke", action="store_true", help="冒烟测试：max_codes=20, epochs=1, batch 256")
    p.add_argument("--dual_head", action="store_true", help="双头回归：DualLoss=EMD+λHuber，默认关保 baseline")
    p.add_argument("--pure_reg", action="store_true", help="纯回归消融：仅 Huber(ret_pred)，分类头无梯度")
    p.add_argument("--lambda_reg", type=float, default=(0.3 if retail else config['LAMBDA_REG']),
                   help="双头回归项权重 λ（主链路 0.2；retail wrapper 0.3）")
    p.add_argument("--huber_delta", type=float, default=config['HUBER_DELTA'], help="Huber delta")
    p.add_argument("--gate_head", action=argparse.BooleanOptionalAction, default=config["GATE_HEAD"],
                   help="交易门头：模型增加 sigmoid gate 头，BCE 监督是否交易（默认关）")
    p.add_argument("--gate_loss_lambda", type=float, default=config["GATE_LOSS_LAMBDA"],
                   help="交易门损失权重（默认 0.3）")
    p.add_argument("--normalize", choices=["per_code", "rolling", "relative"], default=config["NORMALIZE"])
    if not retail:
        p.add_argument("--context-membership", choices=[PAST_ONLY_CONTEXT_MEMBERSHIP],
                       help="按历史成员构造预热截面，须使用 relative、seq_len=60 和 --no_cache")
    p.add_argument("--rolling_scope", choices=list(ROLLING_SCOPES), default=config["ROLLING_SCOPE"],
                   help="rolling 子集范围 e0..e5（默认 e5=含 G9 raw 全量；非 rolling 时忽略）")
    p.add_argument("--label_mode", choices=["absolute", "excess", "crash_conditioned"], default=config["LABEL_MODE"],
                   help="标签口径：absolute=原始未来收益（默认）；excess=按日截面超额收益；crash_conditioned=崩盘日标签归零")
    p.add_argument("--cs_rank", action=argparse.BooleanOptionalAction, default=config['CS_RANK'],
                   help="启用逐日全市场截面 rank 特征（默认开；列 cs_<feature> 追加并旁路归一化）")
    p.add_argument("--cs_rank_features", nargs="*", default=config["CS_RANK_FEATURES"],
                   help="cs_rank 特征子集；缺省用 DEFAULT_CS_RANK_FEATURES 的 16 个独立特征")
    p.add_argument("--mkt_factors", action=argparse.BooleanOptionalAction, default=config["MKT_FACTORS"],
                   help="启用全市场截面因子（默认开；列 mkt_* 追加在 cs 列之后并旁路归一化）")
    p.add_argument("--mkt_factor_list", nargs="*", default=config["MKT_FACTOR_LIST"],
                   help="市场因子子集；缺省用 DEFAULT_MKT_FACTOR_FEATURES 的 11 个因子")
    p.add_argument("--feature_cols", nargs="*", default=None, help="显式特征列子集；缺省按 normalize 推导")
    p.add_argument("--featurenum", type=int, default=None,
                   help="模型输入维度；缺省按实测派生，显式值与实测不符则报错")
    p.add_argument("--seed", type=int, default=config["SEED"], help="全局随机种子（默认 42）")
    p.add_argument("--scheduler", choices=["ReduceLROnPlateau", "CosineAnnealingWarmRestarts", "CosineWarmup"],
                   default=config["scheduler"], help="LR 调度器（默认 CosineWarmup）")
    p.add_argument("--warmup_epochs", type=int, default=config["WARMUP_EPOCHS"],
                   help="CosineWarmup 预热轮数（默认 3）")
    p.add_argument("--cache_dir", type=str, default=config["CACHE_DIR"],
                   help="feature memmap 缓存根目录（默认 None：CNN_DATA_CACHE > 平台默认）")
    p.add_argument("--no_cache", action="store_true", help="关闭 feature memmap 缓存，回到原内存路径")
    p.add_argument("--rebuild_cache", action="store_true", help="跳过缓存命中，强制重建并写新 generation")
    p.add_argument("--prefetch_factor", type=int, default=config["PREFETCH_FACTOR"],
                   help="DataLoader 每 worker 预取批数（默认 None=PyTorch 的 2）。"
                        "调低到 1 可省每 worker 1 个 batch 常驻内存；需 --num_workers>0")
    p.add_argument("--cudnn_benchmark", action="store_true",
                   help="设 torch.backends.cudnn.benchmark=True（输入尺寸固定时自动选最快卷积算法）。"
                        "注意与 set_all_seeds 的 deterministic=True 冲突：开启后同种子不再逐位可复现")
    # 模型选择
    p.add_argument("--model", choices=["cnn_transformer", "retail_friendly"],
                   default=("retail_friendly" if retail else "cnn_transformer"),
                   help="模型架构（默认 cnn_transformer；retail wrapper 缺省 retail_friendly）")
    # 零售模型专属参数
    p.add_argument("--pos_weight", type=float, default=2.0,
                   help="零售模型 BCEWithLogitsLoss 正类权重（>1 → FP 惩罚更大 → 更高 precision）")
    p.add_argument("--gamma_neg", type=float, default=4.0,
                   help="兼容保留（ASL 遗留，已弃用，实际损失以 pos_weight 为准）")
    p.add_argument("--default_threshold", type=float, default=(0.65 if retail else 0.5),
                   help="零售模型初始决策阈值（主链路 0.5；retail wrapper 0.65）")
    p.add_argument("--target_precision", type=float, default=0.75,
                   help="零售模型阈值校准目标 precision")
    # 市场状态自适应损失加权
    p.add_argument("--sample_weight", action=argparse.BooleanOptionalAction, default=config['SAMPLE_WEIGHT'],
                   help="启用崩盘日样本加权（截面中位数收益 < threshold 时权重 = factor）")
    p.add_argument("--sample_weight_threshold", type=float, default=config['SAMPLE_WEIGHT_THRESHOLD'],
                   help="崩盘日阈值：截面中位数收益低于此值视为崩盘日（默认 -0.02）")
    p.add_argument("--sample_weight_factor", type=float, default=config['SAMPLE_WEIGHT_FACTOR'],
                   help="崩盘日样本权重倍数（默认 2.0）")
    # 封存评估
    p.add_argument("--sealed", action="store_true", help="启用封存模式：训练完成后创建不可变封存清单")
    p.add_argument("--sealed_start", type=str, default=None,
                   help="封存评估区间起始（默认 TEST_START）")
    p.add_argument("--sealed_end", type=str, default=None,
                   help="封存评估区间结束（默认 TEST_END）")
    p.add_argument("--sealed_manifest", type=str, default="auto",
                   help="封存清单路径（默认 run_log_dir/sealed_manifest.json；'auto' 自动派生）")
    args = p.parse_args(argv)
    if args.bound_supervised_init:
        provided = sys.argv[1:] if argv is None else argv
        allowed = {"--bound_supervised_init", "--bound_run_spec"}
        if retail or args.bound_run_spec is None or any(
                token.startswith("--") and token.split("=",1)[0] not in allowed for token in provided):
            p.error("bound initialization requires --bound_run_spec only; legacy/retail overrides unsupported")
    elif args.bound_run_spec is not None:
        p.error("--bound_run_spec requires explicit --bound_supervised_init")
    return args


def apply_args_to_config(cfg: dict, args, *, retail: bool = False) -> None:
    """CLI→config 单一装配（T13 复用出口；主/零售共享，零行为漂移）。

    retail=True 走 retail_* 命名空间隔离（training.preprocessing），并兼容
    gamma_neg 遗留键（实际损失以 pos_weight 为准）；其余键与 train.main 内联一致。
    """
    cfg['PARQUET_PATH'] = args.parquet
    cfg['SEQ_LEN'] = args.seq_len
    cfg['HORIZON'] = args.horizon
    cfg['BATCH_SIZE'] = args.batch_size
    cfg['NUM_WORKERS'] = args.num_workers
    cfg['PREFETCH_FACTOR'] = args.prefetch_factor
    cfg['TRAIN_START'] = args.train_start
    cfg['TRAIN_END'] = args.train_end
    cfg['VAL_START'] = args.val_start
    cfg['VAL_END'] = args.val_end
    cfg['TEST_START'] = args.test_start
    cfg['TEST_END'] = args.test_end
    cfg['EPOCHS'] = args.epochs
    cfg['PATIENCE'] = args.patience
    cfg['LEARNING_RATE'] = args.lr
    cfg['MAX_CODES'] = args.max_codes
    cfg['MAX_WINDOWS_PER_CODE'] = args.max_windows_per_code
    cfg['DUAL_HEAD'] = args.dual_head
    cfg['PURE_REG'] = args.pure_reg
    cfg['LAMBDA_REG'] = args.lambda_reg
    cfg['HUBER_DELTA'] = args.huber_delta
    cfg['GATE_HEAD'] = args.gate_head
    cfg['GATE_LOSS_LAMBDA'] = args.gate_loss_lambda
    cfg['GATE_POS_WEIGHT'] = config.get('GATE_POS_WEIGHT', 0.5)  # 暂不暴露 CLI，保持默认
    cfg['CNNTransformerConfig']['gate_head'] = args.gate_head
    cfg['SEED'] = args.seed
    cfg['scheduler'] = args.scheduler
    cfg['WARMUP_EPOCHS'] = args.warmup_epochs
    cfg['ROLLING_SCOPE'] = args.rolling_scope
    cfg['FEATURE_COLS'] = args.feature_cols
    cfg['LABEL_MODE'] = args.label_mode
    cfg['CS_RANK'] = args.cs_rank
    cfg['CS_RANK_FEATURES'] = args.cs_rank_features
    cfg['MKT_FACTORS'] = args.mkt_factors
    cfg['MKT_FACTOR_LIST'] = args.mkt_factor_list
    cfg.update(build_cache_settings(args))
    if (membership := getattr(args, "context_membership", None)) is not None:
        cfg["CONTEXT_MEMBERSHIP"] = membership
    else:
        cfg.pop("CONTEXT_MEMBERSHIP", None)
    cfg['MODEL'] = args.model
    cfg['RETAIL_POS_WEIGHT'] = args.pos_weight
    cfg['RETAIL_GAMMA_NEG'] = getattr(args, 'gamma_neg', 4.0)
    cfg['RETAIL_LAMBDA_REG'] = args.lambda_reg
    cfg['RETAIL_DEFAULT_THRESHOLD'] = args.default_threshold
    cfg['RETAIL_TARGET_PRECISION'] = args.target_precision
    cfg['SAMPLE_WEIGHT'] = args.sample_weight
    cfg['SAMPLE_WEIGHT_THRESHOLD'] = args.sample_weight_threshold
    cfg['SAMPLE_WEIGHT_FACTOR'] = args.sample_weight_factor
    _configure_preprocessing(cfg, args.normalize, args.rolling_scope, retail=retail)


def build_parquet_data_config(cfg: dict) -> ParquetDataConfig:
    """由运行时 config 派生 ParquetDataConfig（T13 复用出口；含 label/cs/mkt 透传）。"""
    return ParquetDataConfig(
        parquet_path=cfg['PARQUET_PATH'],
        seq_len=cfg['SEQ_LEN'],
        horizon=cfg['HORIZON'],
        bins=cfg['BINS'],
        batch_size=cfg['BATCH_SIZE'],
        num_workers=cfg['NUM_WORKERS'],
        normalize=cfg['NORMALIZE'],
        rolling_scope=cfg['ROLLING_SCOPE'],
        label_mode=cfg.get('LABEL_MODE', 'absolute'),
        feature_cols=cfg.get('FEATURE_COLS'),
        cs_rank=cfg.get('CS_RANK', False),
        cs_rank_features=cfg.get('CS_RANK_FEATURES'),
        mkt_factors=cfg.get('MKT_FACTORS', False),
        mkt_factor_list=cfg.get('MKT_FACTOR_LIST'),
        scaler_path=cfg.get('SCALER_PATH'),
        max_codes=cfg.get('MAX_CODES'),
        max_windows_per_code=cfg.get('MAX_WINDOWS_PER_CODE'),
        cache_enabled=cfg.get('CACHE_ENABLED', False),
        cache_dir=cfg.get('CACHE_DIR'),
        rebuild_cache=cfg.get('REBUILD_CACHE', False),
        context_membership=cfg.get("CONTEXT_MEMBERSHIP", LEGACY_CONTEXT_MEMBERSHIP),
        prefetch_factor=cfg.get('PREFETCH_FACTOR'),
        sample_weight=cfg.get('SAMPLE_WEIGHT', False),
        sample_weight_threshold=cfg.get('SAMPLE_WEIGHT_THRESHOLD', -0.02),
        sample_weight_factor=cfg.get('SAMPLE_WEIGHT_FACTOR', 2.0),
        gate_head=cfg.get('GATE_HEAD', False),
    )


def build_cache_settings(args) -> dict:
    """由 CLI 派生 CACHE_* 配置；--no_cache 时回到 cache_enabled=False 原内存路径。"""
    return {
        "CACHE_ENABLED": not args.no_cache,
        "CACHE_DIR": args.cache_dir,
        "REBUILD_CACHE": args.rebuild_cache,
    }


def _resolve_sealed_manifest_path(sealed_manifest_arg: str, config: dict) -> str:
    """解析封存清单路径。

    ``--sealed_manifest auto`` 时自动派生为 ``run_log_dir/sealed_manifest.json``，
    否则直接使用用户指定的路径。

    Args:
        sealed_manifest_arg: CLI 传入的 ``--sealed_manifest`` 值
        config: 运行时配置（需含 ``run_log_dir`` 键）

    Returns:
        解析后的封存清单绝对路径
    """
    if sealed_manifest_arg == "auto":
        run_log_dir = config.get("run_log_dir", config.get("LOG_DIR", "./logs"))
        return os.path.join(run_log_dir, SEALED_MANIFEST_FILENAME)
    return sealed_manifest_arg


def _create_sealed_manifest_after_training(args, config: dict, history, best_path: str) -> None:
    """训练完成后创建封存清单。

    仅在 ``--sealed`` 启用时调用。从训练历史中提取指标快照，
    计算环境指纹，持久化到封存清单路径。

    Args:
        args: CLI 解析结果
        config: 运行时配置
        history: ``trainer.get_training_history()`` 返回值
        best_path: 最佳模型检查点路径
    """
    sealed_manifest_path = _resolve_sealed_manifest_path(args.sealed_manifest, config)
    sealed_start = args.sealed_start or config.get("TEST_START", "2026-01-01")
    sealed_end = args.sealed_end or config.get("TEST_END")
    if sealed_end is None:
        sealed_end = ""

    # 从 history 提取指标快照
    metrics: dict[str, float] = {}
    if config.get("MODEL") == "retail_friendly":
        # 零售模式：history 含 calibration_report
        calib = history.get("calibration_report", {})
        metrics["calibrated_threshold"] = history.get("calibrated_threshold", float("nan"))
        metrics["calibration_precision"] = calib.get("precision", float("nan"))
        metrics["calibration_recall"] = calib.get("recall", float("nan"))
    else:
        # CNNTransformer 模式：history=(train_losses, val_losses, train_accs, val_accs)
        train_losses, val_losses, train_accs, val_accs = history
        metrics["final_train_loss"] = float(train_losses[-1]) if train_losses else float("nan")
        metrics["final_train_acc"] = float(train_accs[-1]) if train_accs else float("nan")
        if val_losses:
            metrics["final_val_loss"] = float(val_losses[-1])
            metrics["final_val_acc"] = float(val_accs[-1]) if val_accs else float("nan")
        metrics["best_model_exists"] = os.path.isfile(best_path)

    create_sealed_manifest(
        config=config,
        train_range=(config.get("TRAIN_START", ""), config.get("TRAIN_END", "")),
        val_range=(config.get("VAL_START", ""), config.get("VAL_END", "")),
        sealed_range=(sealed_start, sealed_end),
        metrics_snapshot=metrics,
        parquet_path=config.get("PARQUET_PATH"),
        output_dir=os.path.dirname(sealed_manifest_path),
    )
    logger = logging.getLogger(__name__)
    logger.info("封存清单已创建: %s", sealed_manifest_path)
    print(f"封存清单: {sealed_manifest_path}")


def main():
    args = parse_args()
    if args.bound_supervised_init:
        from training.bound_initialization import execute_bound_initialization, read_run_spec

        result = execute_bound_initialization(read_run_spec(args.bound_run_spec))
        print(f"BOUND_INITIALIZATION status={result.status} run_dir={result.held.logger_manager.run_log_dir}")
        return result
    # seed 必须在数据构建与模型初始化之前生效，保证 E1–E4 同一种子可复现
    set_all_seeds(args.seed)
    if args.smoke:
        args.max_codes = 20
        args.epochs = 1
        config['EPOCHS'] = 1
        config['BATCH_SIZE'] = 256
        args.batch_size = 256
        print(">>> SMOKE 模式：max_codes=20, epochs=1")

    # 覆盖 config（T13：经 apply_args_to_config 单一装配，主/零售共享）
    apply_args_to_config(config, args)
    apply_cudnn_settings(args.cudnn_benchmark)
    if args.smoke and args.max_codes is None:
        config['MAX_CODES'] = 20
    config["CNNTransformerConfig"]['seq_len'] = config['SEQ_LEN']
    parquet_cfg = build_parquet_data_config(config)

    print("=" * 60)
    print("Parquet 直通训练配置:")
    for k, v in config.items():
        if k in ("BINS", "CNNTransformerConfig", "EMLossConfig"):
            continue
        print(f"  {k}: {v}")
    print(f"  BINS: len={len(config['BINS'])} {config['BINS'][:3]}...{config['BINS'][-3:]}")
    print(f"  CNNTransformerConfig: {config['CNNTransformerConfig']}")
    if config["CACHE_ENABLED"]:
        print(f"  CACHE: enabled, rebuild={config['REBUILD_CACHE']}, root={resolve_cache_root(config['CACHE_DIR'])}")
    else:
        print("  CACHE: disabled (原内存路径)")
    print("=" * 60)

    # 日志（config.json 单次发布：featurenum 回填后经 save_config 原子写，避免多写/半写）
    # LoggerManager 会将 config 持久化到 logs/run_xxx/config.json，需确保可序列化
    log_config = {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in config.items()}
    logger_manager = LoggerManager(log_dir=config['LOG_DIR'])
    logger = logging.getLogger(__name__)
    logger.info("=== Parquet 训练开始 ===")
    config["run_log_dir"] = logger_manager.run_log_dir

    # 封存守卫：检查该运行目录是否已被封存
    if args.sealed:
        sealed_manifest_path = _resolve_sealed_manifest_path(args.sealed_manifest, config)
        try:
            guard_sealed(sealed_manifest_path, config, config.get('PARQUET_PATH'))
        except SealedEvalError:
            logger.error("封存拒绝：该运行目录已被封存且指纹匹配")
            raise

    # 数据集（T13：经 build_parquet_data_config 单一派生）
    logger.info("=== 初始化数据集 ===")

    # 若 smoke 模式，使用更小的时间范围以加速
    if args.smoke:
        # 仍用全量时间但限制 codes，足够快
        pass

    train_start = config['TRAIN_START']
    train_end = config['TRAIN_END']
    val_start = None if args.no_val else config['VAL_START']
    val_end = None if args.no_val else config['VAL_END']
    test_start = None if args.no_val else config['TEST_START']
    test_end = None if args.no_val else config['TEST_END']

    # 若用户未指定验证集时间但 smoke，也创建验证集以测试完整链路
    # 当前仅训练/验证进入 Trainer；test 需全量数据落盘后评估，smoke 时不创建以免空数据报错
    train_loader, val_loader, _scaler_stats = ParquetDataset.create_dataloaders(
        parquet_cfg,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        scaler_path=config['SCALER_PATH'],
    )
    train_dataset = cast(ParquetDataset, train_loader.dataset)
    dataset_scaler = train_dataset.scaler_stats
    actual_featurenum = resolve_featurenum(args.featurenum, train_dataset.num_features)
    if config["NORMALIZE"] == "rolling":
        if not isinstance(dataset_scaler, _RollingDatasetState):
            raise ValueError("rolling 数据集缺少有效 preprocessing identity")
        preprocessing_metadata = build_preprocessing_metadata(
            "rolling",
            dataset_scaler,
            train_dataset.feature_cols,
            actual_featurenum,
            config["SEQ_LEN"],
            config["CNNTransformerConfig"]["num_classes"],
            scope=config["ROLLING_SCOPE"],
            seed=config["SEED"],
            feature_cols_out=train_dataset.feature_cols_out,
        )
        preprocessing_metadata["rolling_audit"] = dict(train_dataset.rolling_audit)
    else:
        preprocessing_metadata = {
            "mode": config["NORMALIZE"],
            "seed": config.get("SEED"),
            "schema_manifest": getattr(dataset_scaler, "identity_manifest", None),
            "schema_identity": getattr(dataset_scaler, "identity_hash", None),
            "feature_cols": list(train_dataset.feature_cols),
            "feature_cols_out": list(train_dataset.feature_cols_out),
            "featurenum": actual_featurenum,
            "seq_len": config["SEQ_LEN"],
            "num_classes": config["CNNTransformerConfig"]["num_classes"],
        }
    if config["CS_RANK"]:
        preprocessing_metadata["cs_rank"] = True
        preprocessing_metadata["cs_rank_features"] = list(train_dataset.cs_rank_features)
    if config["MKT_FACTORS"]:
        preprocessing_metadata["mkt_factors"] = True
        preprocessing_metadata["mkt_factor_list"] = list(train_dataset.mkt_factor_features)
    if "CONTEXT_MEMBERSHIP" in config:
        preprocessing_metadata["context_membership"] = parquet_cfg.context_membership
    log_config["preprocessing"] = preprocessing_metadata
    config["preprocessing"] = preprocessing_metadata
    logger.info(f"训练集样本数: {len(train_dataset):,}")
    if val_loader is not None:
        val_dataset = cast(ParquetDataset, val_loader.dataset)
        logger.info(f"验证集样本数: {len(val_dataset):,}")
    # test 集日志（不入 Trainer，仅记录，待 2026 数据增量后可用）
    if test_start:
        logger.info(f"测试集预留: {test_start} ~ {test_end or '至今'} (当前 parquet 至 2025-12-31，暂为空)")

    # 校验 val 非空（新切分 2025下半年样本较少，smoke 20股可能仅 ~2k 窗口）
    if val_loader is not None and len(cast(ParquetDataset, val_loader.dataset)) == 0:
        logger.warning("验证集为空，请检查 VAL_START/VAL_END 与 max_codes 组合")

    # featurenum 以实测为权威（rolling 与非 rolling 一致，仅告警并自动校正）
    if actual_featurenum != config["CNNTransformerConfig"]['featurenum']:
        logger.warning(f"特征数不匹配: config={config['CNNTransformerConfig']['featurenum']} vs 实际={actual_featurenum}，已自动校正")
        config["CNNTransformerConfig"]['featurenum'] = actual_featurenum
        log_config["CNNTransformerConfig"]['featurenum'] = actual_featurenum
    # 单次原子发布（含 preprocessing 与 featurenum 回填），半写由 tmp+os.replace 拦截
    logger_manager.save_config(log_config)
    logger.info(f"config.json 已发布: featurenum={actual_featurenum}")

    # 模型
    logger.info("=== 初始化模型 ===")
    model, model_cfg = build_model(config, actual_featurenum=actual_featurenum)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    logger.info(f"可训练比例: {100*trainable_params/total_params:.2f}%")
    if config.get("MODEL") == "retail_friendly":
        logger.info(f"模型: RetailFriendlyModel 输入 [B, F={model_cfg.featurenum}, T={model_cfg.seq_len}] → bin_logits[B] + ret_pred[B]")
        logger.info(f"损失: RetailLoss(BCEWithLogits pos_weight={args.pos_weight} + {args.lambda_reg}×Huber)")
    else:
        logger.info(f"模型输入: [batch, featurenum={model_cfg.featurenum}, seq_len={model_cfg.seq_len}] -> {cast(Any, model_cfg).num_classes} 类")

    # 损失 & 优化器
    logger.info("=== 初始化损失与优化器 ===")
    criterion = build_criterion(config)
    if config['PURE_REG']:
        logger.info(f"纯回归 PureRegLoss: Huber(δ={config['HUBER_DELTA']})，分类头 logits 不参与损失（无梯度）")
    elif config['DUAL_HEAD']:
        logger.info(f"双头 DualLoss: EMD + λ={config['LAMBDA_REG']} Huber(δ={config['HUBER_DELTA']})")
    optimizer, scheduler = build_optimizer_scheduler(model, config)

    # 训练
    logger.info("=== 开始训练 ===")
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=cast(torch.utils.data.DataLoader, val_loader),
        criterion=criterion,
        optimizer=optimizer,
        scheduler=cast(Any, scheduler),
    )
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.warning("训练被中断")

    # 可视化
    history = trainer.get_training_history()
    if config.get("MODEL") == "retail_friendly":
        # 零售模式：保存校准报告
        report_path = os.path.join(config["run_log_dir"], "calibration_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(history["calibration_report"], f, indent=2, ensure_ascii=False)
        logger.info(f"校准报告已保存: {report_path}")
        print(f"\n校准后阈值: {history['calibrated_threshold']:.3f}")
        print(f"校准 precision: {history['calibration_report'].get('precision', 'N/A'):.2%}")
    else:
        train_losses, _, train_accs, _ = history
        try:
            vis_path = os.path.join(config["run_log_dir"], "training_curve.png")
            if val_loader is not None:
                _, val_losses, _, val_accs = history
            else:
                val_losses, val_accs = [], []
            Visualizer.plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path=vis_path)
            logger.info(f"训练曲线已保存: {vis_path}")
        except (OSError, RuntimeError, TypeError, ValueError) as e:
            logger.warning(f"可视化失败: {e}")

    # 加载最佳模型（T14：新 dict / 旧裸 state_dict 均兼容，map_location 到 DEVICE）
    best_path = os.path.join(config["run_log_dir"], "best_model.pth")
    if os.path.exists(best_path):
        meta = load_model_state(best_path, model, map_location=config['DEVICE'])
        logger.info(f"已加载最佳模型: {best_path}"
                    + (f" (epoch={meta['epoch']})" if meta["epoch"] is not None else ""))
    else:
        logger.warning(f"未找到最佳模型: {best_path}")

    # 封存清单：如果启用封存模式，创建封存清单
    if args.sealed:
        _create_sealed_manifest_after_training(args, config, history, best_path)

    logger.info("=== 训练结束 ===")
    print(f"\n训练完成，日志目录: {config['run_log_dir']}")
    print(f"最佳模型: {best_path}")
    print(f"训练曲线: {os.path.join(config['run_log_dir'], 'training_curve.png')}")

if __name__ == "__main__":
    main()
