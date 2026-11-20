"""52->11 零重训映射评估（T03 Step1，只读评估，不改训练链路）.

链路：best_model.pth(52类) -> 验证集推理 logits -> softmax ->
  exp_ret=(probs*centers52).sum(-1), centers52=config.defaults.DEFAULT_CENTERS
  （bins_to_centers(BINS) 派生，T09 方案A；旧 linspace(-0.255,0.255,52)已删） ->
  np.digitize(exp_ret, bins11), bins11 默认百分制
  [-15,-10,-6,-3,-1,1,3,6,10,15]（内部 /100 化为小数，与 exp_ret 同单位；
  可经 --bins11_pct 传入 T02 冻结 bins 覆盖） ->
  对比 52 原样：RankIC / 分位命中 / Top10%。

约束：不改 train.py 默认链路，不改 BINS/num_classes(52)；
  training/metrics.py 的 num_classes 默认 6 已过时，本脚本一律显式传参。

horizon：``--horizon`` 默认 ``backtest.cnn_adapter.predictions.PREDICTED_HORIZON``（当前 10）。
  产出缓存的 ``true_ret`` 必须与该常量一致，否则 ``scripts/run_backtest.load_preds`` 的
  horizon 自证会拒绝该 npz；显式传其它值会告警并产出 H≠PREDICTED_HORIZON 的缓存。

用法：
  uv run --project . python -m scripts.eval_bins_mapping --max_codes 20
  uv run --project . python -m scripts.eval_bins_mapping --checkpoint logs/run_xxx/best_model.pth
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from backtest.cnn_adapter.cache import save_prediction_cache
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON
from config.defaults import DEFAULT_BINS, DEFAULT_CENTERS
from data.dataset import ParquetDataConfig, ParquetDataset, _RollingDatasetState
from data.labels import rank_ic
from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from training.checkpoint import load_model_state
from training.metrics import calculate_latter_half_metrics
from training.preprocessing import (
    DEFAULT_ROLLING_SCOPE,
    ROLLING_SCOPES,
    EvalPreprocessing,
)
from training.preprocessing import default_scaler_path as _default_scaler_path_canonical
from training.preprocessing import load_run_config as _load_run_config_canonical
from training.preprocessing import resolve_eval_featurenum as _resolve_eval_featurenum_canonical
from training.preprocessing import resolve_eval_mode_scope as _resolve_eval_mode_scope_canonical
from training.preprocessing import resolve_eval_scaler_path as _resolve_eval_scaler_path_canonical

# T09 方案A：CENTERS 由 BINS 经 bins_to_centers 派生（旧 linspace(-0.255,0.255,52)
# 已删；1.52 倍漂移/排序不变声明见 config/defaults.bins_to_centers）。
CENTERS52 = np.asarray(DEFAULT_CENTERS, dtype=np.float64)
DEFAULT_BINS11_PCT = [-15, -10, -6, -3, -1, 1, 3, 6, 10, 15]  # 百分制，内部/100
DEFAULT_BINS13_PCT = [-15, -10, -7, -4, -2, -0.5, 0.5, 2, 4, 7, 10, 15]  # 百分制，内部/100
DEFAULT_BINS52 = DEFAULT_BINS
NUM_CLASSES52 = 52
# ROLLING_SCOPES / DEFAULT_ROLLING_SCOPE / EVAL_MODES / 默认 scaler 路径唯一源见
# training.preprocessing（T08 收敛）；本模块保留同名兼容 re-export。


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_checkpoint(path: str | None) -> str:
    if path:
        return path
    cands = sorted(glob.glob("logs/run_*/best_model.pth"))
    if not cands:
        raise FileNotFoundError("未找到 logs/run_*/best_model.pth，请用 --checkpoint 指定")
    return cands[-1]


def _load_run_config(ckpt_path: str) -> dict:
    """读 checkpoint 同目录 config.json（唯一实现见 training.preprocessing）。"""
    return _load_run_config_canonical(ckpt_path)


def default_scaler_path(mode: str) -> str | None:
    """各 mode 的 scaler 回退路径（唯一实现见 training.preprocessing）。"""
    return _default_scaler_path_canonical(mode)


def resolve_scaler_path(run_cfg: dict, mode: str, cli_override: str | None = None) -> str | None:
    """scaler 路径优先级（唯一实现见 training.preprocessing，保持旧 (run_cfg, mode) 签名）。"""
    return _resolve_eval_scaler_path_canonical(run_cfg, mode, cli_override)


def resolve_eval_featurenum(run_cfg: dict, cli_featurenum: int | None = None) -> int:
    """featurenum 实测派生（唯一实现见 training.preprocessing）。

    绝不静默回退到历史 45；无 metadata 且未显式给出时直接抛错提示所需信息。
    """
    return _resolve_eval_featurenum_canonical(run_cfg, cli_featurenum)


def load_eval_preprocessing(
    ckpt_path: str, scaler_override: str | None = None, scope_override: str | None = None
) -> EvalPreprocessing:
    """Load the checkpoint's preprocessing contract before constructing evaluation data.

    mode ∈ {relative, per_code, rolling}。scaler 路径优先级：CLI > checkpoint 同目录
    config.json 的 preprocessing.state_path/scaler_path/SCALER_PATH > 顶层 SCALER_PATH >
    默认（rolling 缺省 e5，relative 无 state）。rolling 入 scope e0..e5，异 scope
    （state scope != 请求 scope）直接抛错，不静默复用；relative 无持久 state，按
    COLUMN_RULES 重建并校验 feature_cols_out 与 checkpoint 一致。
    """
    run_cfg = _load_run_config(ckpt_path)
    # T08 收敛+T09 保留旧签名：mode/scope 校验唯一实现见
    # training.preprocessing.resolve_eval_mode_scope。
    mode, _ = _resolve_eval_mode_scope_canonical(run_cfg, scope_override)
    metadata = run_cfg.get("preprocessing") or {}
    feature_cols = metadata.get("feature_cols")
    if feature_cols is not None:
        feature_cols = list(feature_cols)
    if mode == "relative":
        from data.scaler import RelativeScaler
        from data.schema import DEFAULT_CS_RANK_FEATURES, DEFAULT_MKT_FACTOR_FEATURES

        if not feature_cols:
            raise ValueError("relative 评估需要 checkpoint preprocessing.feature_cols")
        scaler = RelativeScaler(feature_cols=feature_cols, add_mask=True)
        # 仿 reader.py 构建完整 feature_cols_out（含 cs_rank + mkt_factors 傍路列）
        scaler_out = list(scaler.feature_cols_out)
        if run_cfg.get("CS_RANK"):
            cs_features = list(run_cfg.get("CS_RANK_FEATURES") or DEFAULT_CS_RANK_FEATURES)
            scaler_out += [f"cs_{f}" for f in cs_features]
        if run_cfg.get("MKT_FACTORS"):
            mkt_features = list(run_cfg.get("MKT_FACTOR_LIST") or DEFAULT_MKT_FACTOR_FEATURES)
            scaler_out += list(mkt_features)
        metadata_out = metadata.get("feature_cols_out")
        if metadata_out is not None and list(metadata_out) != scaler_out:
            raise ValueError("relative feature_cols_out 与 rules 重建结果不匹配")
        return EvalPreprocessing(
            "relative", scaler, feature_cols, None, run_cfg, None, scaler_out
        )
    scaler_path = resolve_scaler_path(run_cfg, mode, scaler_override)
    if scaler_path and not os.path.isabs(scaler_path):
        candidates = [scaler_path, os.path.join(os.path.dirname(ckpt_path), scaler_path)]
        scaler_path = next((path for path in candidates if os.path.exists(path)), candidates[0])
    if mode == "rolling":
        if not scaler_path or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"rolling evaluation 必须提供 rolling state: {scaler_path}")
        state = _RollingDatasetState.load(scaler_path)
        requested_scope = scope_override or metadata.get("scope")
        if requested_scope is not None and state.normalizer.config.scope != requested_scope:
            raise ValueError(
                f"rolling scope 不匹配：state={state.normalizer.config.scope!r} vs 请求={requested_scope!r}"
            )
        if metadata.get("schema_identity") and metadata["schema_identity"] != state.identity_hash:
            raise ValueError("rolling schema identity 不匹配")
        if feature_cols is not None and feature_cols != state.feature_cols:
            raise ValueError("rolling feature schema 不匹配")
        state_cols = list(state.feature_cols)
        return EvalPreprocessing(
            "rolling", state, feature_cols, state.identity_hash, run_cfg, scaler_path,
            list(state.normalizer.output_feature_cols(state_cols)),
        )
    from data.scaler import PerCodeGroupedScaler

    if isinstance(scaler_path, str) and os.path.exists(scaler_path):
        scaler = PerCodeGroupedScaler.load(scaler_path)
        if not isinstance(scaler, PerCodeGroupedScaler):
            raise ValueError("per_code checkpoint 禁止加载 rolling state")
        if metadata.get("schema_identity") and metadata["schema_identity"] != scaler.identity_hash:
            raise ValueError("per_code schema identity 不匹配")
        if feature_cols is not None:
            scaler.validate_requested_schema(feature_cols)
        return EvalPreprocessing(
            "per_code", scaler, feature_cols, scaler.identity_hash, run_cfg, scaler_path,
            list(scaler.feature_cols_out),
        )
    metadata_out = metadata.get("feature_cols_out")
    return EvalPreprocessing(
        "per_code", None, feature_cols, metadata.get("schema_identity"), run_cfg, scaler_path,
        list(metadata_out) if metadata_out is not None else None,
    )


def load_run_model_cfg(ckpt_path: str) -> dict:
    """优先读 checkpoint 同目录 config.json 的 CNNTransformerConfig；附 pure_reg 模式标志（旧 ckpt 缺键默认 False）。"""
    run_cfg = _load_run_config(ckpt_path)
    if run_cfg:
        mc = run_cfg.get("CNNTransformerConfig") or {}
        if mc.get("num_classes", 52) != NUM_CLASSES52:
            raise ValueError(f"checkpoint 非 52 类模型：{mc.get('num_classes')}（本脚本只评估 52 类零重训映射）")
        mc["pure_reg"] = bool(run_cfg.get("PURE_REG", False))
        return mc
    return {"pure_reg": False}


def validate_preprocessing_dimensions(
    preprocessing: EvalPreprocessing,
    model_config: dict,
    seq_len: int,
    cli_feature_cols: list[str] | None,
) -> None:
    """Reject metadata, CLI, state, and model dimension mismatches."""
    metadata = preprocessing.run_config.get("preprocessing") or {}
    for key, expected in (("featurenum", model_config.get("featurenum")), ("num_classes", NUM_CLASSES52)):
        if metadata.get(key) is not None and expected is not None and int(metadata[key]) != int(expected):
            raise ValueError(f"preprocessing {key} 不匹配：metadata={metadata[key]} vs expected={expected}")
    if metadata.get("seq_len") is not None and int(metadata["seq_len"]) != seq_len:
        raise ValueError(f"preprocessing seq_len 不匹配：metadata={metadata['seq_len']} vs CLI={seq_len}")
    if cli_feature_cols and preprocessing.feature_cols and cli_feature_cols != preprocessing.feature_cols:
        raise ValueError("checkpoint feature_cols 与 CLI feature_cols 顺序不匹配")
    metadata_out = metadata.get("feature_cols_out")
    if (
        metadata_out is not None
        and preprocessing.feature_cols_out is not None
        and list(metadata_out) != list(preprocessing.feature_cols_out)
    ):
        raise ValueError("preprocessing feature_cols_out 与重建输出列不匹配")
    if preprocessing.feature_cols and model_config.get("featurenum"):
        if preprocessing.mode == "rolling":
            state = preprocessing.scaler_stats
            if not isinstance(state, _RollingDatasetState):
                raise ValueError("rolling preprocessing state 类型不匹配")
            expected_output = len(state.normalizer.output_feature_cols(preprocessing.feature_cols))
        elif preprocessing.mode == "relative":
            from data.scaler import RelativeScaler

            scaler = preprocessing.scaler_stats
            if not isinstance(scaler, RelativeScaler):
                raise ValueError("relative preprocessing state 类型不匹配")
            expected_output = len(preprocessing.feature_cols_out) if preprocessing.feature_cols_out else len(scaler.feature_cols_out)
        else:
            from data.scaler import PerCodeGroupedScaler

            scaler = preprocessing.scaler_stats
            if not isinstance(scaler, PerCodeGroupedScaler):
                raise ValueError("per_code preprocessing state 类型不匹配")
            expected_output = len(scaler.feature_cols_out)
        if int(model_config["featurenum"]) != expected_output:
            raise ValueError("checkpoint preprocessing feature schema 与模型 featurenum 不匹配")
    if model_config.get("seq_len", seq_len) != seq_len:
        raise ValueError(f"seq_len 不匹配：checkpoint={model_config['seq_len']} vs CLI={seq_len}")
    if model_config.get("num_classes", NUM_CLASSES52) != NUM_CLASSES52:
        raise ValueError("num_classes 不匹配")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """无 scipy 依赖的 Spearman（rank 后 Pearson；唯一实现见 data.labels.rank_ic）."""
    return rank_ic(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


def _resolve_eval_rolling_scope(preprocessing: EvalPreprocessing) -> str:
    """评估 rolling_scope：优先 checkpoint preprocessing.scope，其次 state 自带 scope，默认 e5。"""
    metadata = preprocessing.run_config.get("preprocessing") or {}
    if metadata.get("scope"):
        return str(metadata["scope"])
    normalizer = getattr(preprocessing.scaler_stats, "normalizer", None)
    scope = getattr(getattr(normalizer, "config", None), "scope", None)
    return str(scope) if scope else DEFAULT_ROLLING_SCOPE


def build_val_loader(args, preprocessing: EvalPreprocessing) -> tuple[DataLoader, ParquetDataset]:
    from data.reader import LEGACY_CONTEXT_MEMBERSHIP

    run_cfg = preprocessing.run_config
    metadata = run_cfg.get("preprocessing") or {}
    membership = run_cfg.get("CONTEXT_MEMBERSHIP", metadata.get("context_membership", LEGACY_CONTEXT_MEMBERSHIP))
    if metadata.get("context_membership", membership) != membership:
        raise ValueError("checkpoint context_membership 与训练配置不匹配")
    cfg = ParquetDataConfig(
        parquet_path=args.parquet,
        seq_len=args.seq_len,
        horizon=args.horizon,
        bins=list(DEFAULT_BINS52),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        normalize=preprocessing.mode,
        rolling_scope=(
            _resolve_eval_rolling_scope(preprocessing)
            if preprocessing.mode == "rolling" else DEFAULT_ROLLING_SCOPE
        ),
        max_codes=(args.max_codes if args.max_codes > 0 else None),
        max_windows_per_code=args.max_windows_per_code,
        start_date=args.val_start,
        end_date=args.val_end,
        feature_cols=preprocessing.feature_cols or args.feature_cols,
        cs_rank=run_cfg.get("CS_RANK", False),
        cs_rank_features=run_cfg.get("CS_RANK_FEATURES"),
        mkt_factors=run_cfg.get("MKT_FACTORS", False),
        mkt_factor_list=run_cfg.get("MKT_FACTOR_LIST"),
        role="evaluation",
        label_mode=run_cfg.get("LABEL_MODE", "absolute"),
        require_labels=not getattr(args, "inference_only", False),
        context_membership=membership,
    )
    scaler_stats = preprocessing.scaler_stats
    if scaler_stats is not None:
        print(f"[eval] 复用训练 {preprocessing.mode} state: {getattr(preprocessing, 'scaler_path', None)}")
    elif preprocessing.mode == "rolling" or not args.allow_fit_scaler:
        raise FileNotFoundError(
            f"正式评估必须复用训练 scaler，但文件不存在: {preprocessing.scaler_path}；"
            "调试时显式传入 --allow_fit_scaler"
        )
    else:
        raise ValueError("--allow_fit_scaler 仅允许显式 per_code 调试，但 evaluation Dataset 禁止临时 fit")
    ds = ParquetDataset(cfg, scaler_stats=scaler_stats)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)
    return loader, ds


@torch.no_grad()
def evaluate(args) -> dict:
    set_seed(args.seed)
    if args.horizon != PREDICTED_HORIZON:
        warnings.warn(
            f"--horizon {args.horizon} ≠ PREDICTED_HORIZON={PREDICTED_HORIZON}："
            "本次产出的预测缓存 true_ret 为 H≠谱系常量，"
            "scripts/run_backtest.load_preds 的 horizon 自证会拒绝该缓存",
            UserWarning,
            stacklevel=2,
        )
    ckpt_path = resolve_checkpoint(args.checkpoint)
    print(f"[eval] checkpoint: {ckpt_path}")
    preprocessing = load_eval_preprocessing(ckpt_path, args.scaler_path, getattr(args, "rolling_scope", None))
    mc = load_run_model_cfg(ckpt_path)
    validate_preprocessing_dimensions(preprocessing, mc, args.seq_len, args.feature_cols)
    pure_reg = bool(mc.get("pure_reg", False))
    featurenum = resolve_eval_featurenum(preprocessing.run_config, getattr(args, "featurenum", None))
    loader, ds = build_val_loader(args, preprocessing)
    if preprocessing.feature_cols and ds.feature_cols != preprocessing.feature_cols:
        raise ValueError("evaluation feature schema 不匹配")
    if featurenum != ds.num_features:
        raise ValueError(f"特征数不一致：checkpoint={featurenum} vs 验证集={ds.num_features}")
    model_cfg = ModelConfig(
        featurenum=featurenum, seq_len=args.seq_len, num_classes=NUM_CLASSES52,
        cnn_out_channels=int(mc.get("cnn_out_channels", 128)),
        cnn_kernel_sizes=list(mc.get("cnn_kernel_sizes", [1, 3, 5, 7, 10])),
        d_model=int(mc.get("d_model", 256)), nhead=int(mc.get("nhead", 8)),
        num_encoder_layers=int(mc.get("num_encoder_layers", 4)),
        dropout_rate=float(mc.get("dropout_rate", 0.3)),
        gate_head=bool(mc.get("gate_head", False)),
    )
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNTransformer(model_cfg).to(device)
    load_model_state(ckpt_path, model, map_location=device, strict=True)  # T14：新 dict/旧裸均兼容
    model.eval()

    bins11 = np.array(args.bins11_pct if args.bins11_pct else DEFAULT_BINS11_PCT,
                      dtype=np.float64) / 100.0  # 化为小数单位
    bins13 = np.array(args.bins13_pct if args.bins13_pct else DEFAULT_BINS13_PCT,
                      dtype=np.float64) / 100.0
    all_probs, all_pred52, all_true52, all_true_ret = [], [], [], []
    all_ret_pred = []
    all_dates = []
    all_codes = []
    offset = 0
    for xb, yb, *_ in loader:  # dataset 现返 3 元 (x, y_cls, y_ret)，*_ 兼容双头
        n = xb.shape[0]
        out = model(xb.to(device))
        if isinstance(out, tuple) and len(out) == 3:
            logits, ret_pred, _ = out  # gate_head 模型忽略 gate 输出
        elif isinstance(out, tuple) and len(out) == 2:
            logits, ret_pred = out
        else:
            raise ValueError("checkpoint 模型输出 schema 必须是 (logits, ret_pred) 或 (logits, ret_pred, gate)")
        all_ret_pred.append(ret_pred.cpu().numpy())
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_pred52.append(probs.argmax(axis=1))
        all_true52.append(yb.numpy())
        # 按顺序对齐连续真值（shuffle=False，offset 与 dataset.index 对应）
        def _get_true_ret(i, base_offset=offset):
            lp = ds.index[base_offset + i][1] + ds.config.seq_len - 1
            g = ds.groups[ds.index[base_offset + i][0]]
            if args.y_ret_type == "open_close":
                bo = g["open"][lp + 1]
                sc = g["close"][lp + 1 + ds.config.horizon]
                return sc / bo - 1.0 if bo > 0 and not np.isnan(bo) and not np.isnan(sc) else np.nan
            return float(g["future_ret"][lp])
        tr = np.array([_get_true_ret(i) for i in range(n)])
        pairs = [ds.index[offset + i] for i in range(n)]
        dt = np.array([ds.groups[p[0]]["kline_time"][p[1] + ds.config.seq_len - 1] for p in pairs])
        all_codes.append(np.asarray([p[0] for p in pairs]))
        all_true_ret.append(tr)
        all_dates.append(dt)
        offset += n
    probs = np.concatenate(all_probs)
    pred52 = np.concatenate(all_pred52)
    true52 = np.concatenate(all_true52)
    true_ret = np.concatenate(all_true_ret)
    exp_ret = np.concatenate(all_ret_pred) if pure_reg else (probs * CENTERS52).sum(axis=1)

    # 交易推理模式：尾部样本没有标签，不能计算任何标签指标（也不得把 NaN 当 0）。
    # 只导出预测与标签可用性，供下游账户回测使用；IC/准确率另按有效标签子集计算。
    if getattr(args, "inference_only", False):
        dates = np.concatenate(all_dates)
        codes = np.concatenate(all_codes)
        label_ok = ds.label_availability()
        if args.preds_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.preds_cache)), exist_ok=True)
            save_prediction_cache(args.preds_cache, exp_ret, true_ret, dates, codes)
            print(f"[eval] 推理预测已缓存: {args.preds_cache} "
                  f"(样本 {len(exp_ret):,}，有标签 {int(label_ok.sum()):,}，"
                  f"无标签 {int((~label_ok).sum()):,})")
        return {
            "purpose": "trading_inference",
            "require_labels": False,
            "label_mode": preprocessing.run_config.get("LABEL_MODE", "absolute"),
            "horizon": int(args.horizon),
            "n_samples": int(len(exp_ret)),
            "n_labeled": int(label_ok.sum()),
            "n_unlabeled": int((~label_ok).sum()),
            "first_signal_date": str(np.min(dates))[:10],
            "last_signal_date": str(np.max(dates))[:10],
            "label_metrics": "not_computed_in_inference_mode",
        }

    pred11 = np.digitize(exp_ret, bins11).astype(int)  # 0..10
    true11 = np.digitize(true_ret, bins11).astype(int)
    pred13 = np.digitize(exp_ret, bins13).astype(int)  # 0..12
    true13 = np.digitize(true_ret, bins13).astype(int)

    # --- 52 原样指标 ---
    acc52 = float((pred52 == true52).mean())
    lh_p, lh_r = calculate_latter_half_metrics(
        torch.from_numpy(true52), torch.from_numpy(pred52), num_classes=NUM_CLASSES52
    )
    rank_ic = spearman(exp_ret, true_ret)
    # --- 11/13 映射指标 ---
    acc11 = float((pred11 == true11).mean())
    acc13 = float((pred13 == true13).mean())
    # 分位命中：exp_ret 五分位 vs true_ret 五分位一致率
    pq = np.quantile(exp_ret, [0.2, 0.4, 0.6, 0.8])
    tq = np.quantile(true_ret, [0.2, 0.4, 0.6, 0.8])
    quint_hit = float((np.digitize(exp_ret, pq) == np.digitize(true_ret, tq)).mean())
    # Top10%：预测 exp_ret 最高 10% 样本的平均真实收益 / 为正占比
    thr = np.quantile(exp_ret, 0.9)
    top_mask = exp_ret >= thr
    top10_mean = float(true_ret[top_mask].mean()) if top_mask.any() else 0.0
    top10_pos = float((true_ret[top_mask] > 0).mean()) if top_mask.any() else 0.0
    bot_mask = exp_ret <= np.quantile(exp_ret, 0.1)
    spread = float(top10_mean - (true_ret[bot_mask].mean() if bot_mask.any() else 0.0))

    dates = np.concatenate(all_dates)
    uniq_dates = np.unique(dates)
    daily_ics, daily_spreads, xs_sizes = [], [], []
    daily_lh_p, daily_lh_r = [], []
    t05_m, t05_p, t1_m, t1_p, t5_m, t5_p, t10_m, t10_p = [], [], [], [], [], [], [], []
    tn5_m, tn5_p, tn10_m, tn10_p, tn15_m, tn15_p, tn20_m, tn20_p = [], [], [], [], [], [], [], []
    for d in uniq_dates:
        m = dates == d
        nsz = int(m.sum())
        if nsz < 100:
            continue
        e, r = exp_ret[m], true_ret[m]
        p52 = pred52[m]
        t52 = true52[m]
        half = NUM_CLASSES52 // 2
        bin_pred = (p52 >= half).astype(np.int32)
        bin_true = (t52 >= half).astype(np.int32)
        tp = int(np.sum((bin_true == 1) & (bin_pred == 1)))
        fp = int(np.sum((bin_true == 0) & (bin_pred == 1)))
        fn = int(np.sum((bin_true == 1) & (bin_pred == 0)))
        lh_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        lh_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        daily_lh_p.append(lh_prec)
        daily_lh_r.append(lh_rec)
        daily_ics.append(spearman(e, r))
        xs_sizes.append(nsz)
        for k, lm, lp in ((0.005, t05_m, t05_p), (0.01, t1_m, t1_p), (0.05, t5_m, t5_p), (0.10, t10_m, t10_p)):
            top = r[e >= np.quantile(e, 1 - k)]
            lm.append(float(top.mean()) if top.size else 0.0)
            lp.append(float((top > 0).mean()) if top.size else 0.0)
        order = np.argsort(-e)
        for nn, lnm, lnp in ((5, tn5_m, tn5_p), (10, tn10_m, tn10_p), (15, tn15_m, tn15_p), (20, tn20_m, tn20_p)):
            topn = r[order[:nn]]
            lnm.append(float(topn.mean()) if topn.size else 0.0)
            lnp.append(float((topn > 0).mean()) if topn.size else 0.0)
        bot10 = r[e <= np.quantile(e, 0.1)]
        bm = float(bot10.mean()) if bot10.size else 0.0
        daily_spreads.append(t10_m[-1] - bm)
    xs_ok = bool(daily_ics)
    avg_sz = int(np.mean(xs_sizes)) if xs_ok else 0
    xs = {
        "xs_ndays": len(daily_ics),
        "xs_avg_size": avg_sz,
        "xs_rank_ic_mean": float(np.mean(daily_ics)) if xs_ok else 0.0,
        "xs_rank_ic_median": float(np.median(daily_ics)) if xs_ok else 0.0,
        "xs_rank_ic_pos_rate": float(np.mean(np.array(daily_ics) > 0)) if xs_ok else 0.0,
        "xs_top05_mean": float(np.mean(t05_m)) if xs_ok else 0.0,
        "xs_top05_pos_rate": float(np.mean(t05_p)) if xs_ok else 0.0,
        "xs_top1_mean": float(np.mean(t1_m)) if xs_ok else 0.0,
        "xs_top1_pos_rate": float(np.mean(t1_p)) if xs_ok else 0.0,
        "xs_top5_mean": float(np.mean(t5_m)) if xs_ok else 0.0,
        "xs_top5_pos_rate": float(np.mean(t5_p)) if xs_ok else 0.0,
        "xs_top10_mean": float(np.mean(t10_m)) if xs_ok else 0.0,
        "xs_top10_pos_rate": float(np.mean(t10_p)) if xs_ok else 0.0,
        "xs_spread_mean": float(np.mean(daily_spreads)) if xs_ok else 0.0,
        "xs_spread_median": float(np.median(daily_spreads)) if xs_ok else 0.0,
        "xs_spread_pos_rate": float(np.mean(np.array(daily_spreads) > 0)) if xs_ok else 0.0,
        "xs_lh_prec_mean": float(np.mean(daily_lh_p)) if xs_ok else 0.0,
        "xs_lh_rec_mean": float(np.mean(daily_lh_r)) if xs_ok else 0.0,
        "xs_lh_>0_prec_days": float(np.mean(np.array(daily_lh_p) > 0.5)) if xs_ok else 0.0,
        "xs_top1_daily_picks": max(1, int(avg_sz * 0.01)) if xs_ok else 0,
        "xs_top05_daily_picks": max(1, int(avg_sz * 0.005)) if xs_ok else 0,
        "xs_topn5_mean": float(np.mean(tn5_m)) if xs_ok else 0.0,
        "xs_topn5_pos_rate": float(np.mean(tn5_p)) if xs_ok else 0.0,
        "xs_topn10_mean": float(np.mean(tn10_m)) if xs_ok else 0.0,
        "xs_topn10_pos_rate": float(np.mean(tn10_p)) if xs_ok else 0.0,
        "xs_topn15_mean": float(np.mean(tn15_m)) if xs_ok else 0.0,
        "xs_topn15_pos_rate": float(np.mean(tn15_p)) if xs_ok else 0.0,
        "xs_topn20_mean": float(np.mean(tn20_m)) if xs_ok else 0.0,
        "xs_topn20_pos_rate": float(np.mean(tn20_p)) if xs_ok else 0.0,
    }

    report = {
        "checkpoint": ckpt_path, "n": len(true52), "pure_reg": pure_reg,
        "bins11_pct": list(args.bins11_pct or DEFAULT_BINS11_PCT),
        "bins13_pct": list(args.bins13_pct or DEFAULT_BINS13_PCT),
        "acc52": acc52, "latter_half_precision52": lh_p, "latter_half_recall52": lh_r,
        "rank_ic_exp_vs_true": rank_ic, "quintile_hit": quint_hit,
        "acc11_mapped": acc11, "acc13_mapped": acc13, "top10_mean_true_ret": top10_mean,
        "top10_pos_rate": top10_pos, "top10_bottom10_spread": spread,
        **xs,
    }
    print("=" * 60)
    if pure_reg:
        print("[eval] pure_reg 模式：exp_ret=ret_pred，分类头未训练（52acc 仅供参考）")
    print(f"[eval] n={report['n']} bins11(百分制)={report['bins11_pct']}")
    print(f"[eval] bins13(百分制)={report['bins13_pct']}")
    print(f"  52原样: acc={acc52:.4f} 后半P={lh_p:.4f} R={lh_r:.4f} RankIC={rank_ic:.4f}")
    print(f"  11映射: acc={acc11:.4f} 五分位命中={quint_hit:.4f}")
    print(f"  13映射: acc={acc13:.4f} 五分位命中={quint_hit:.4f}")
    print(f"  Top10%: mean_true_ret={top10_mean:.4f} 为正率={top10_pos:.4f} 多空spread={spread:.4f}")
    print("=== 日截面指标 (per-date, 跳过截面<100样本) ===")
    if xs["xs_ndays"]:
        print(f"  截面数: {xs['xs_ndays']} 天 (日均样本 ~{xs['xs_avg_size']})")
        print(f"  截面RankIC: mean={xs['xs_rank_ic_mean']:.4f}"
              f" median={xs['xs_rank_ic_median']:.4f} >0天占比={xs['xs_rank_ic_pos_rate']:.4f}")
        print(f"  Top0.5%: mean_true_ret={xs['xs_top05_mean']:.4f} 为正率={xs['xs_top05_pos_rate']:.4f}"
              f" (日均选股 ~{xs['xs_top05_daily_picks']} 只)")
        print(f"  Top1%:  mean_true_ret={xs['xs_top1_mean']:.4f} 为正率={xs['xs_top1_pos_rate']:.4f}"
              f" (日均选股 ~{xs['xs_top1_daily_picks']} 只)")
        print(f"  Top5%:  mean_true_ret={xs['xs_top5_mean']:.4f} 为正率={xs['xs_top5_pos_rate']:.4f}")
        print(f"  Top10%: mean_true_ret={xs['xs_top10_mean']:.4f} 为正率={xs['xs_top10_pos_rate']:.4f}")
        print(f"  Top5只:  mean_true_ret={xs['xs_topn5_mean']:.4f} 为正率={xs['xs_topn5_pos_rate']:.4f}")
        print(f"  Top10只: mean_true_ret={xs['xs_topn10_mean']:.4f} 为正率={xs['xs_topn10_pos_rate']:.4f}")
        print(f"  Top15只: mean_true_ret={xs['xs_topn15_mean']:.4f} 为正率={xs['xs_topn15_pos_rate']:.4f}")
        print(f"  Top20只: mean_true_ret={xs['xs_topn20_mean']:.4f} 为正率={xs['xs_topn20_pos_rate']:.4f}")
        print(f"  多空spread(Top10%-Bot10%): mean={xs['xs_spread_mean']:.4f}"
              f" median={xs['xs_spread_median']:.4f} >0天占比={xs['xs_spread_pos_rate']:.4f}")
    else:
        print("  (无有效截面, 全部日期样本数<100)")
    print("=" * 60)
    if args.preds_cache:
        cache = {
            "exp_ret": exp_ret,
            "true_ret": true_ret,
            "dates": dates,
            "codes": np.concatenate(all_codes) if all_codes else np.asarray([], dtype="U1"),
        }
        # T10 统一写盘：经 adapter cache.save 落盘（内部走
        # data.schema.validate_prediction_cache_arrays 锁 4 字段），
        # 与 run_eval_pipeline 产出互相可读。
        os.makedirs(os.path.dirname(os.path.abspath(args.preds_cache)), exist_ok=True)
        save_prediction_cache(args.preds_cache, cache["exp_ret"], cache["true_ret"],
                              cache["dates"], cache["codes"])
        print(f"[eval] 逐样本预测已缓存: {args.preds_cache} (exp_ret/true_ret/dates/codes, 后续统计免推理)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[eval] 报告已保存: {args.out}")
    return report


def parse_args():
    p = argparse.ArgumentParser(description="52->11 零重训映射评估")
    p.add_argument("--checkpoint", default=None, help="best_model.pth，默认最新 logs/run_*/best_model.pth")
    p.add_argument("--parquet", default="Z:/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet")
    p.add_argument("--val_start", default="2025-07-01")
    p.add_argument("--val_end", default="2025-12-31")
    p.add_argument("--feature_cols", nargs="*", default=None,
                   help="特征列列表；默认 None 自动推导")
    p.add_argument("--seq_len", type=int, default=60)
    p.add_argument("--horizon", type=int, default=PREDICTED_HORIZON,
                   help=f"预测 horizon（默认 {PREDICTED_HORIZON}，与 adapter 谱系常量一致）；"
                        "产出缓存的 true_ret 必须与 PREDICTED_HORIZON 一致，否则下游 run_backtest 自证会拒绝")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--preds_cache", default=None, help="逐样本预测缓存 npz 路径 (exp_ret/true_ret/dates/codes，codes 为逐样本股票代码)")
    p.add_argument("--max_codes", type=int, default=20)
    p.add_argument("--max_windows_per_code", type=int, default=None)
    p.add_argument("--scaler_path", default=None, help="覆盖 checkpoint metadata 中的 scaler/state 路径")
    p.add_argument("--rolling_scope", choices=list(ROLLING_SCOPES), default=None,
                   help="仅 rolling：声明期望 scope e0..e5，与 state/metadata 不一致直接报错（不静默复用）")
    p.add_argument("--featurenum", type=int, default=None,
                   help="模型输入维度；缺省从 metadata.featurenum/feature_cols_out 派生，缺失则报错")
    p.add_argument("--allow_fit_scaler", action="store_true",
                   help="保留旧 CLI 兼容；正式 evaluation 始终禁止临时 fit scaler")
    p.add_argument("--bins11_pct", type=float, nargs="+", default=None, help="T02 冻结 bins（百分制），默认 [-15..15]")
    p.add_argument("--bins13_pct", type=float, nargs="+", default=None, help="13 映射 bins（百分制），默认 [-15..15]")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--y_ret_type", default="open_open", choices=["open_open", "open_close"])
    p.add_argument("--inference_only", action="store_true",
                   help="交易推理模式：只要求历史窗口（require_labels=False），"
                        "覆盖到数据末日；不因未来标签缺失丢弃信号。"
                        "无标签样本的 true_ret 为 NaN，评价侧必须按 label_available 过滤")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
