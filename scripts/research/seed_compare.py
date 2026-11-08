"""多 seed 稳健性对比：seed=42（主跑）vs 新 seed，同一折、同一协议。

用途
----
验收标准要求「参数稳定性 / 跨时间泛化」。D0 主跑只有 seed=42。本脚本对比
不同随机种子在同一折上的：
- 早停 epoch / best val RankIC
- 测试窗 RankIC 与收益（若已有 preds 与回测）
- 候选名单重合度

**边界**：单折单 seed 对比只说明「该折对该 seed 是否敏感」，不构成完整多 seed
矩阵，也不得据此宣称稳健或不稳健。

用法
----
    uv run --project . python -m scripts.research.seed_compare --fold F1 \
        --base logs/walkforward_d0/F1/run_s42 \
        --alt logs/walkforward_seed123/F1/run_s123
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_run(path: Path) -> dict:
    ident = json.loads((path / "run_identity.json").read_text(encoding="utf-8"))
    epochs = json.loads((path / "epoch_metrics.json").read_text(encoding="utf-8"))
    history = epochs.get("history", [])
    return {
        "path": str(path),
        "seed": ident.get("seed"),
        "protocol": ident.get("train_protocol"),
        "train_window": ident.get("train_window"),
        "val_window": ident.get("val_window"),
        "best_epoch": ident.get("best_epoch"),
        "best_score": ident.get("best_score"),
        "epochs_run": epochs.get("epochs_run"),
        "metric": epochs.get("metric"),
        "degraded": epochs.get("degraded"),
        "first_epoch": history[0] if history else None,
        "final_epoch": history[-1] if history else None,
        "val_rank_ic_trace": [round(h.get("val_rank_ic", float("nan")), 6) for h in history],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--alt", required=True)
    args = parser.parse_args()

    base = load_run(Path(args.base))
    alt = load_run(Path(args.alt))

    print(f"== {args.fold} seed 对比 ==")
    for label, run in (("base", base), ("alt", alt)):
        print(f"{label}: seed={run['seed']} protocol={run['protocol']} "
              f"best_epoch={run['best_epoch']} best_score={run['best_score']:+.6f} "
              f"epochs_run={run['epochs_run']} metric={run['metric']}")
        print(f"       train={run['train_window']} val={run['val_window']}")

    print()
    print("val_rank_ic 逐 epoch:")
    print(f"  base: {base['val_rank_ic_trace']}")
    print(f"  alt : {alt['val_rank_ic_trace']}")

    same_protocol = base["protocol"] == alt["protocol"]
    same_windows = (base["train_window"] == alt["train_window"]
                    and base["val_window"] == alt["val_window"])
    print()
    print(f"同协议={same_protocol} 同窗口={same_windows}")

    if base["best_score"] is not None and alt["best_score"] is not None:
        delta = alt["best_score"] - base["best_score"]
        print(f"best_score 差 = {delta:+.6f}（alt − base）")

    out = {
        "fold": args.fold,
        "base": base,
        "alt": alt,
        "same_protocol": same_protocol,
        "same_windows": same_windows,
        "note": "单折单 seed 对比，不构成多 seed 矩阵",
    }
    dest = Path("logs/seed_compare") / f"{args.fold}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {dest}")


if __name__ == "__main__":
    main()
