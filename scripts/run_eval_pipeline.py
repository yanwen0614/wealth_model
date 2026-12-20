"""全流程评估脚本：scaler → 推理缓存 → OHLC 路径表 —步到位。

渐进式接口：先 run 不指定 --checkpoint 查看默认跑什么，再显式传参精确控制。

scaler/mode 解析（与 eval_bins_mapping.load_eval_preprocessing 一致）：
  mode ∈ {relative, per_code, rolling}；rolling scope ∈ {e0..e5}，默认按 checkpoint
  preprocessing.scope 解析（缺省回退 e5）。scaler 路径优先级：① CLI --scaler_path；
  ② checkpoint 同目录 config.json 的 preprocessing.state_path/scaler_path/SCALER_PATH
  （+顶层 SCALER_PATH，以此为准）；③ 默认（rolling → logs/rolling_e5/scaler_rolling_e5.pkl，
  relative 无持久 state 按 COLUMN_RULES 重建，per_code → logs/scaler_per_code.pkl）。
  异 scope/identity 直接抛错，不静默复用；模型维度由 preprocessing.featurenum/
  feature_cols_out 实测派生（缺失则报错，绝不静默 45）。

五项取数说明（给定 run_dir / preds 缓存即可输出，不重跑训练）：
  1. IC/ICIR：eval_bins_mapping 报告 rank_ic_exp_vs_true + xs_rank_ic_*（日截面 RankIC 均值/中位数/>0占比）。
  2. top-bottom：top10_bottom10_spread + xs_spread_*（Top10%-Bot10% 多空 spread）。
  3. 换手成本后收益：scripts/run_backtest.py（逐笔 A 股费用模型：买卖佣金万2.5 最低5元 +
     卖出印花税万2.5，--capital 折算最低佣金）→ metrics.json 各 topn annual/sharpe/mdd +
     excess_annual（相对大盘指数 close-to-close 基准，默认 000300.SH）。
  4. fallback 比例：<run_log_dir>/config.json -> preprocessing.rolling_audit（fallback_ratio/
     fallback_values/rolling_values；仅 rolling 有，per_code/relative 无此键）。
  5. winsor 统计：同一 rolling_audit（constant_iqr_values/missing_values/neutral_fallback_values）。
回测口径（引用 backtest/engine.py，不重实现）：T 日决策→T+1 open 买入→T+1+horizon open 卖出
  （horizon = ``backtest.cnn_adapter.predictions.PREDICTED_HORIZON``＝10，open-open 口径，
  详见 backtest/engine.py 模块 docstring 与 run_backtest.py NOTE）。产出的预测缓存
  ``true_ret`` 与 OHLC 路径表必须同用该常量，否则 ``scripts/run_backtest.load_preds``
  的 horizon 自证会拒绝该缓存。

E0–E5 / relative 评估命令（checkpoint 路径已按 scope 隔离，位置参数直接透传）：
  bash scripts/run_eval_full.sh logs/rolling_e0/<run>/best_model.pth 2026-01-01 2026-08-31
  bash scripts/run_eval_full.sh logs/rolling_e2/<run>/best_model.pth 2026-01-01 2026-08-31
  bash scripts/run_eval_full.sh logs/rolling_e5/<run>/best_model.pth 2026-01-01 2026-08-31
  bash scripts/run_eval_full.sh logs/relative/<run>/best_model.pth 2026-01-01 2026-08-31
  rolling_audit 取数：jq .preprocessing.rolling_audit <run_log_dir>/config.json
  preds 缓存须含 exp_ret/true_ret/dates/codes；同名 best_model.pth 须显式 --preds_out 防覆盖。

用法：
  # 默认：最新 checkpoint + 2026 验证 + 全市场
  uv run --project . python -m scripts.run_eval_pipeline

  # 指定 checkpoint 和时间范围
  uv run --project . python -m scripts.run_eval_pipeline \
    --checkpoint logs/run_20260905_010942/best_model.pth \
    --parquet data/test/train_data/train_data_v1_F60_20130101-20260831_26c3db036a26.parquet \
    --start 2026-01-01 --end 2026-08-31 \
    --batch_size 512 --num_workers 0

  # 仅生成 ohlc（跳过推理，适用于已有 preds_cache）
  uv run --project . python -m scripts.run_eval_pipeline --ohlc-only

  # 仅推理（跳过 build_ohlc_path，适用于已有 ohlc npz）
  uv run --project . python -m scripts.run_eval_pipeline --preds-only

输出（均到 logs/）：
  scaler/state                (relative 无；rolling 复用 logs/rolling_e{scope}/scaler_rolling_e{scope}.pkl；
                               per_code 如不存在时由训练集拟合 logs/scaler_per_code.pkl)
  preds_<tag>_<end>.npz       (tag 默认 checkpoint 文件名 stem；多臂务必显式 --preds_out)
  ohlc_path_<start>_<end>.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import cast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import torch
from torch.utils.data import DataLoader

from backtest.cnn_adapter.cache import save_prediction_cache, validate_ohlc_path_arrays
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON
from config.defaults import DEFAULT_BINS, DEFAULT_CENTERS, DEFAULT_PARQUET
from data.dataset import ParquetDataConfig, ParquetDataset, _RollingDatasetState
from data.scaler import PerCodeGroupedScaler, RelativeScaler
from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from scripts.build_ohlc_path import build_ohlc_path
from training.checkpoint import load_model_state
from training.preprocessing import DEFAULT_ROLLING_SCOPE, ROLLING_SCOPES, resolve_eval_context_membership
from training.preprocessing import resolve_eval_featurenum as _resolve_eval_featurenum_canonical
from training.preprocessing import resolve_eval_mode_scope as _resolve_eval_mode_scope_canonical
from training.preprocessing import resolve_eval_scaler_path as _resolve_eval_scaler_path_canonical

# T09 方案A：CENTERS 由 BINS 经 bins_to_centers 派生（旧 linspace(-0.255,0.255,52)
# 已删；1.52 倍漂移/排序不变声明见 config/defaults.bins_to_centers）。
CENTERS52 = np.asarray(DEFAULT_CENTERS, dtype=np.float64)

# ROLLING_DEFAULT/PER_CODE 默认路径唯一源见 training.preprocessing（T08 收敛）。


def resolve_eval_mode_scope(run_cfg: dict, cli_scope: str | None = None) -> tuple[str, str | None]:
    """评估 mode/scope（唯一实现见 training.preprocessing，保持旧签名兼容）。"""
    return _resolve_eval_mode_scope_canonical(run_cfg, cli_scope)


def resolve_eval_scaler_path(run_cfg: dict, cli_override: str | None = None) -> str | None:
    """scaler 路径优先级（唯一实现见 training.preprocessing，保持旧 (run_cfg, cli) 签名）。"""
    return _resolve_eval_scaler_path_canonical(run_cfg, None, cli_override)


def resolve_eval_featurenum(run_cfg: dict, cli_featurenum: int | None = None) -> int:
    """featurenum 实测派生（唯一实现见 training.preprocessing，保持旧签名兼容）。"""
    return _resolve_eval_featurenum_canonical(run_cfg, cli_featurenum)


def resolve_latest_checkpoint() -> str:
    cands = sorted(glob.glob("logs/run_*/best_model.pth"))
    if not cands:
        raise FileNotFoundError(
            "未找到 logs/run_*/best_model.pth，请用 --checkpoint 指定"
        )
    return cands[-1]


def load_checkpoint_config(ckpt_path: str) -> tuple[dict, dict]:
    from data.reader import LEGACY_CONTEXT_MEMBERSHIP

    cfg_path = os.path.join(os.path.dirname(ckpt_path), "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"checkpoint 同目录缺少 config.json: {cfg_path}")
    with open(cfg_path) as f:
        run_cfg = json.load(f)
    membership = resolve_eval_context_membership(run_cfg)
    if membership != LEGACY_CONTEXT_MEMBERSHIP:
        raise ValueError(f"run_eval_pipeline 不支持 context_membership={membership!r}，"
                         "请使用 walkforward_fullcalendar 或 eval_bins_mapping")
    mc = run_cfg.get("CNNTransformerConfig") or {}
    mc["pure_reg"] = bool(run_cfg.get("PURE_REG", False))
    return mc, run_cfg


def build_scaler(
    parquet: str,
    train_start: str,
    train_end: str,
    max_codes: int | None,
    scaler_path: str | None,
    mode: str = "per_code",
    scope: str | None = None,
    feature_cols: list[str] | None = None,
) -> PerCodeGroupedScaler | _RollingDatasetState | RelativeScaler:
    if mode == "relative":
        # relative 无持久 state：按 COLUMN_RULES / FEATURE_GROUPS 确定性重建，绝不 fit。
        if not feature_cols:
            raise ValueError("relative 评估需要 checkpoint preprocessing.feature_cols")
        scaler = RelativeScaler(feature_cols=feature_cols, add_mask=True)
        print(f"[pipeline] relative 无持久 state，按 rules 重建 ({len(scaler.feature_cols_out)} 列)")
        return scaler
    if mode == "rolling":
        # rolling 不拟合：必须复用训练 state，异 scope 直接拒绝（不静默复用）。
        if not scaler_path or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"rolling evaluation 必须提供 rolling state: {scaler_path}")
        state = _RollingDatasetState.load(scaler_path)
        if scope is not None and state.normalizer.config.scope != scope:
            raise ValueError(
                f"rolling scope 不匹配：state={state.normalizer.config.scope!r} vs 请求={scope!r}"
            )
        print(f"[pipeline] 复用 rolling state({state.normalizer.config.scope}): {scaler_path}")
        return state
    if not scaler_path:
        raise ValueError("per_code 评估需要可用的 scaler 路径（复用或拟合）")
    if os.path.exists(scaler_path):
        try:
            cached = PerCodeGroupedScaler.load(scaler_path)
            if cached.fitted:
                print(f"[pipeline] 复用已存在的 scaler: {scaler_path}")
                return cached
        except Exception:  # noqa: BLE001 - scaler 损坏时重拟合，宽捕获是预期的
            print("[pipeline] scaler 损坏，准备重拟合")
    print("[pipeline] 拟合 PerCodeGroupedScaler ...")
    ds = ParquetDataset(
        ParquetDataConfig(
            parquet_path=parquet,
            seq_len=60,
            horizon=PREDICTED_HORIZON,
            bins=list(DEFAULT_BINS),
            batch_size=256,
            num_workers=0,
            normalize="per_code",
            max_codes=max_codes,
            role="training",
            start_date=train_start,
            end_date=train_end,
            feature_cols=feature_cols,
        )
    )
    fitted = ds.scaler_stats
    if not isinstance(fitted, PerCodeGroupedScaler):
        raise TypeError(f"per_code 训练集应产出 PerCodeGroupedScaler，实际为 {type(fitted).__name__}")
    os.makedirs(os.path.dirname(os.path.abspath(scaler_path)), exist_ok=True)
    fitted.save(scaler_path)
    print(f"[pipeline] scaler saved: {scaler_path}")
    return fitted


def run_inference(
    ckpt_path: str,
    parquet: str,
    start: str,
    end: str,
    scaler_stats,
    batch_size: int,
    num_workers: int,
    max_codes: int | None,
    max_windows_per_code: int | None,
    out_path: str,
    featurenum: int | None = None,
    mode: str = "per_code",
    scope: str | None = None,
    feature_cols: list[str] | None = None,
):
    mc, run_cfg = load_checkpoint_config(ckpt_path)
    pure_reg = mc.get("pure_reg", False)
    featurenum = resolve_eval_featurenum(run_cfg, featurenum)
    seq_len = int(run_cfg.get("SEQ_LEN", 60))

    model_cfg = ModelConfig(
        featurenum=featurenum,
        seq_len=seq_len,
        num_classes=52,
        cnn_out_channels=int(mc.get("cnn_out_channels", 128)),
        cnn_kernel_sizes=list(mc.get("cnn_kernel_sizes", [1, 3, 5, 7, 10])),
        d_model=int(mc.get("d_model", 256)),
        nhead=int(mc.get("nhead", 8)),
        num_encoder_layers=int(mc.get("num_encoder_layers", 4)),
        dropout_rate=float(mc.get("dropout_rate", 0.3)),
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNNTransformer(model_cfg).to(device)
    load_model_state(ckpt_path, model, map_location=device, strict=True)  # T14：新 dict/旧裸均兼容
    model.eval()
    print(f"[pipeline] model loaded: {ckpt_path}, featurenum={featurenum}, device={device}")

    # F80 等含面板特征的 checkpoint：必须按训练 config 开启 cs_rank/mkt_factors，
    # 否则数据集只输出 52+mask、与 checkpoint featurenum=80 不匹配。
    cs_rank = bool(run_cfg.get("CS_RANK", False))
    mkt_factors = bool(run_cfg.get("MKT_FACTORS", False))
    ds = ParquetDataset(
        ParquetDataConfig(
            parquet_path=parquet,
            seq_len=seq_len,
            horizon=PREDICTED_HORIZON,
            bins=list(run_cfg.get("BINS") or DEFAULT_BINS),
            batch_size=batch_size,
            num_workers=0,
            normalize=mode,
            rolling_scope=(scope or DEFAULT_ROLLING_SCOPE),
            max_codes=max_codes,
            max_windows_per_code=max_windows_per_code,
            start_date=start,
            end_date=end,
            feature_cols=feature_cols,
            cs_rank=cs_rank,
            cs_rank_features=run_cfg.get("CS_RANK_FEATURES"),
            mkt_factors=mkt_factors,
            mkt_factor_list=run_cfg.get("MKT_FACTOR_LIST"),
            use_precomputed_panel=bool(run_cfg.get("use_precomputed_panel", True)),
            context_membership="legacy_future_live_v1",
            role="evaluation",
            label_mode=run_cfg.get("LABEL_MODE", "absolute"),
        ),
        scaler_stats=scaler_stats,
    )
    if featurenum != ds.num_features:
        raise ValueError(
            f"特征数不一致: checkpoint={featurenum} vs 数据集={ds.num_features}"
        )
    metadata_out = (run_cfg.get("preprocessing") or {}).get("feature_cols_out")
    if metadata_out is not None and list(metadata_out) != list(ds.feature_cols_out):
        raise ValueError("checkpoint preprocessing.feature_cols_out 与数据集输出列不匹配")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    all_probs, all_true_ret, all_dates, all_codes, all_ret_pred = [], [], [], [], []
    offset = 0
    with torch.no_grad():
        for xb, yb, *_ in loader:
            n = xb.shape[0]
            out = model(xb.to(device))
            if isinstance(out, tuple) and len(out) == 2:
                logits, ret_pred = out
                all_ret_pred.append(ret_pred.cpu().numpy())
            else:
                logits = cast(torch.Tensor, out)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            # 真值和日期
            tr = np.array([
                float(ds.groups[ds.index[offset + i][0]]["future_ret"][
                    ds.index[offset + i][1] + seq_len - 1
                ]) for i in range(n)
            ])
            pairs = [ds.index[offset + i] for i in range(n)]
            dt = np.array([
                ds.groups[p[0]]["kline_time"][p[1] + seq_len - 1] for p in pairs
            ])
            all_codes.append(np.asarray([p[0] for p in pairs]))
            all_true_ret.append(tr)
            all_dates.append(dt)
            offset += n

    probs = np.concatenate(all_probs)
    true_ret = np.concatenate(all_true_ret)
    exp_ret = np.concatenate(all_ret_pred) if pure_reg else (probs * CENTERS52).sum(axis=1)
    dates = np.concatenate(all_dates)
    codes = np.concatenate(all_codes)

    cache = {"exp_ret": exp_ret, "true_ret": true_ret, "dates": dates, "codes": codes}
    # T10 统一写盘：经 adapter cache.save 落盘（内部走
    # data.schema.validate_prediction_cache_arrays 锁 4 字段），
    # 与 eval_bins_mapping 产出互相可读。
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_prediction_cache(out_path, cache["exp_ret"], cache["true_ret"],
                          cache["dates"], cache["codes"])
    print(f"[pipeline] preds cache saved: {out_path} ({len(exp_ret):,} samples)")


def main():
    args = parse_args()

    ckpt_path = resolve_latest_checkpoint() if not args.checkpoint else args.checkpoint
    ckpt_stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    _, run_cfg = load_checkpoint_config(ckpt_path)
    parquet = args.parquet if args.parquet else run_cfg.get("PARQUET_PATH", DEFAULT_PARQUET)
    train_start = args.train_start if args.train_start else run_cfg.get("TRAIN_START", "2013-01-01")
    train_end = args.train_end if args.train_end else run_cfg.get("TRAIN_END", "2025-06-30")
    start = args.start if args.start else run_cfg.get("VAL_START", "2026-01-01")
    end = args.end if args.end else run_cfg.get("VAL_END", "2026-08-31")
    max_codes = args.max_codes if args.max_codes > 0 else None
    mode, scope = resolve_eval_mode_scope(run_cfg, getattr(args, "rolling_scope", None))
    scaler_path = resolve_eval_scaler_path(run_cfg, args.scaler_path)
    feature_cols = (run_cfg.get("preprocessing") or {}).get("feature_cols")

    preds_out = args.preds_out or f"logs/preds_{ckpt_stem}_{end}.npz"
    ohlc_out = args.ohlc_out or f"logs/ohlc_path_{start}_{end}.npz"

    print("=" * 60)
    print(f"[pipeline] checkpoint: {ckpt_path}")
    print(f"[pipeline] parquet: {parquet}")
    print(f"[pipeline] 推理时间: {start} ~ {end}")
    print(f"[pipeline] mode/scope: {mode}" + (f"/{scope}" if mode == "rolling" else ""))
    print(f"[pipeline] scaler: {scaler_path}")
    print(f"[pipeline] preds -> {preds_out}")
    print(f"[pipeline] ohlc  -> {ohlc_out}")
    print("=" * 60)

    if not args.ohlc_only:
        scaler_stats = build_scaler(
            parquet, train_start, train_end, max_codes, scaler_path, mode, scope, feature_cols
        )
        run_inference(
            ckpt_path=ckpt_path,
            parquet=parquet,
            start=start,
            end=end,
            scaler_stats=scaler_stats,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_codes=max_codes,
            max_windows_per_code=args.max_windows_per_code,
            out_path=preds_out,
            featurenum=args.featurenum,
            mode=mode,
            scope=scope,
            feature_cols=feature_cols,
        )

    if not args.preds_only:
        # T10 统一：OHLC 经 adapter market 单事实源直读 parquet 构建
        #（build_ohlc_path 为 market.build_ohlc_path_table 薄包装），
        # 落盘前经 validate_ohlc_path_arrays 校验，行数/日期与 parquet 一致。
        ohlc = build_ohlc_path(parquet, start, end, horizon=PREDICTED_HORIZON)
        validate_ohlc_path_arrays(ohlc, ohlc_out)
        os.makedirs(os.path.dirname(os.path.abspath(ohlc_out)), exist_ok=True)
        np.savez(ohlc_out, **ohlc)
        print(f"[pipeline] ohlc path saved: {ohlc_out} ({len(ohlc['codes']):,} rows)")

    print("[pipeline] 完成")


def parse_args():
    p = argparse.ArgumentParser(
        description="全流程评估：scaler → 推理缓存 → OHLC 路径表。"
        "五项取数：IC/ICIR、top-bottom spread、换手成本后收益（run_backtest 逐笔费用模型）、"
        "fallback 比例与 winsor 统计（config.json preprocessing.rolling_audit）；"
        "回测口径 T决策→T+1 open买→T+1+PREDICTED_HORIZON open卖见 backtest/engine.py。",
    )
    p.add_argument("--checkpoint", default=None, help="best_model.pth，默认取最新")
    p.add_argument("--parquet", default=None, help="parquet 路径，默认从 config.json 读")
    p.add_argument("--train_start", default=None, help="训练集起始，默认从 config.json 读")
    p.add_argument("--train_end", default=None, help="训练集截止，默认从 config.json 读")
    p.add_argument("--start", default=None, help="评估/回测起始，默认 2026-01-01")
    p.add_argument("--end", default=None, help="评估/回测截止，默认 2026-08-31")
    p.add_argument("--max_codes", type=int, default=0, help="限制股票数；<=0 表示全市场")
    p.add_argument("--max_windows_per_code", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--scaler_path", default=None, help="scaler 路径，默认从 config.json 读")
    p.add_argument("--rolling_scope", choices=list(ROLLING_SCOPES), default=None,
                   help="仅 rolling：声明期望 scope e0..e5，与 checkpoint/STATE 不一致直接报错（不静默复用）")
    p.add_argument("--featurenum", type=int, default=None,
                   help="模型输入维度；缺省从 config.json preprocessing 派生，缺失则报错")
    p.add_argument("--preds_out", default=None, help="推理缓存 npz 保存路径")
    p.add_argument("--ohlc_out", default=None, help="OHLC 路径表 npz 保存路径")
    p.add_argument("--ohlc-only", action="store_true", help="仅生成 OHLC 路径，跳过推理")
    p.add_argument("--preds-only", action="store_true", help="仅推理，跳过 OHLC 生成")
    return p.parse_args()


if __name__ == "__main__":
    main()
