# Agent Handoff: Pure F71 + `past_only_v1` & `exp-xgb-cnn-blend` Verification

> Last updated: 2026-11-27 22:35 CST (`exp/xgb-cnn-blend` worktree)  
> Goal owner: Continue and close the remaining verification steps in `D:\code\cnn_full_20260905\exp-xgb-cnn-blend` using **real `backtest-core` order-by-order account evaluation** (never rely on RankIC alone).

---

## 1. Environment & Isolation Contract

- **Working directory (worktree)**: `D:\code\cnn_full_20260905\exp-xgb-cnn-blend`
- **Branch**: `exp/xgb-cnn-blend` (branched from `7ee4d60`; do **NOT** edit or write artifacts inside main repo `D:\code\cnn_full_20260905\cnn`)
- **Python interpreter**: `D:\code\cnn_full_20260905\exp-xgb-cnn-blend\.venv\Scripts\python.exe` (linked `.venv`; avoids `uv sync` overhead)
- **Hardware / Memory gotcha**: 16 logical CPUs, RTX 3070 CUDA, observed ~`4.6–5.0 GB` free RAM during heavy runs. **Run only ONE heavy backtest script at a time** (`max_workers=2` max) to avoid memory thrashing.
- **Uncommitted scripts in worktree (`scripts/research/`)**:
  - `build_f80_cache.py`, `exp_xgb_cnn_blend.py`, `exp_v2_10fold.py`, `exp_round2_signals.py`, `exp_round3_exec.py`, `exp_round3_signals.py`, `run_r3b_backtests.py`, `exp_round4_final_blend.py`, `audit_round4_winner.py`, `exp_plateau_scan.py`, `exp_multiparam_plateau.py`
  - `verify_causality_probe.py`, `build_f71_pastonly_cache.py`, `exp_f71_pastonly.py`, `run_f71_cnn_pipeline.py`, `exp_f71_hyperparam_plateau.py`

---

## 2. Interrupted Background Job at Handoff (Ready to Resume)

- **Command to resume**:
  ```powershell
  Set-Location D:\code\cnn_full_20260905\exp-xgb-cnn-blend
  .\.venv\Scripts\python.exe -u -m scripts.research.exp_f71_hyperparam_plateau --workers 2
  ```
- **Exact state at `22:40 CST` (after server restart)**: No Python process is currently running (`PID 85964` was stopped by the `22:39 CST` server restart).
  - **100% finished GPU training + `preds/*.npz` for all 10 folds (`F1..F10`)**:
    `depth4_s42`, `depth6_s42`, `depth8_s42`, `depth6_s123`, `depth6_s2024`, `depth6_decay547`, `depth6_decay365`, `seed_ens_3` in `logs/exp_f71_hyperparam_plateau/preds/`.
  - **Completed backtest folds**: `F1.json`, `F3.json` in `logs/exp_f71_hyperparam_plateau/fold_bt/` (8 folds `F2, F4..F10` remaining; final output will be `logs/exp_f71_hyperparam_plateau/summary_hyperparam_plateau.json`).
- **What next agent should do first**:
  1. Immediately launch the exact command above (`--workers 2`). Both training (`preds/*.npz`) and completed fold backtests (`fold_bt/F1.json`, `fold_bt/F3.json`) are **idempotent & resumable** and will be skipped automatically, jumping straight to backtesting `F2, F4..F10`.
  3. Notice early signal already observed in `F1.json` & `F3.json`:
     - `F1`: `seed_ens_3` passed smoothly at both `thr600` (`+36.94% / +20.04pp`) and `thr800` (`+33.52% / +16.61pp`), whereas single `depth6_s42` jumped from `+16.87%` (`thr600`, fail) to `+68.64%` (`thr800`, pass). `depth4_s42` (`-8.43%`), `depth8_s42` (`+3.67%/-13.24pp`), and `decay547/365` all performed worse on `F1`.
     - `F3`: `seed_ens_3` (`-16.66% / +10.55pp` at `thr800`) beat `depth6_s42` (`-19.19% / +8.02pp`).

---

## 3. Verified Results So Far (Do Not Re-Run Already Completed Experiments)

### A. Causality & Anti-Leakage Audit (`verify_causality_probe.py`)
- Tested F71 + `past_only_v1` causal membership truncation: `end_date=2025-06-30` (5,105 stocks) vs `end_date=2026-09-30` (5,199 stocks, +94 future stocks).
- Result: Exact key match `304,813 == 304,813` (`missing=0, extra=0`), `nan_mismatch=0`, `max_abs_diff = 0.0` across all `(304813, 71)` features and XGB/MLP predictions.

### B. F71 + `past_only_v1` Real `backtest-core` Comparison (`F1–F10` & Post-v2 `F11–F12`)

**1) Tree & MLP models (`logs/exp_f71_pastonly/summary_f71_pastonly_bt.json`, cache `logs/f71_pastonly_cache_2019_2026.npz`, 7,728,823 × 71):**

| Arm (all F71 + `past_only_v1`) | `F1–F10` IC | Config | `F1–F10` Pass | `pos_exc` | Med Ann | Med Exc | Med MDD | `stale` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`xgb_f71_exp`** | 0.0904 | `thr600` | 6/10 | 8/10 | +32.06% | +25.33pp | 11.67% | 0 |
| **`xgb_f71_exp`** | 0.0904 | **`thr800`** | **7/10** | **9/10** | **+58.81%** | **+45.61pp** | **9.74%** | **0** |
| **`xgb_f71_exp`** | 0.0904 | `thr800_stop08_15` | 7/10 | 8/10 | +53.54% | +32.40pp | 10.49% | 0 |
| `mlp_f71` *(RankIC trap!)* | **0.1100** | `thr800` | 2/10 | 4/10 | -11.38% | -7.35pp | 14.25% | 5 |
| `ens_mlp71_xgb71` | 0.1078 | `thr600` | 6/10 | 7/10 | +22.41% | +15.82pp | 11.37% | 0 |
| `ens_mlp71_xgb71` | 0.1078 | `thr800` | 4/10 | 7/10 | +19.19% | +18.24pp | 11.95% | 0 |
| `ens_mlp71_xgb71_cnn` *(mixed w/ F80 CNN)* | 0.1059 | `thr600` | 7/10 | 8/10 | +28.75% | +17.77pp | 10.15% | 1 |

- **`xgb_f71_exp` Post-v2 Dev Windows (`2025-10~2026-09`)**:
  - `F11` (`2025-10-01..2026-03-31`, `raw`): `thr600` `+14.63% / +25.87pp` (PASS, `stale=0`); `thr800` **`+14.41% / +25.65pp`** (`MDD 11.79%`, `stale=0`, PASS).
  - `F12` (`2026-04-01..2026-09-30`, `adjusted_fallback` — raw dir hits `open=0.0` validation error on a 2026 stock): `thr600` `-12.53% / -5.39pp` (FAIL); `thr800` **`+6.19% / +13.33pp`** (`MDD 15.38%`, `stale=0`, PASS); `thr800_stop08_15` `+5.94% / +13.07pp` (PASS).
- **`xgb_f71_exp` `thr800` per-fold breakdown (`F1..F10`)**:
  - PASS (7): `F1 +68.64%/+51.7pp`, `F2 +59.11%/+68.3pp`, `F4 +42.63%/+63.2pp`, `F5 +58.52%/+39.5pp`, `F8 +80.47%/+55.8pp`, `F9 +69.68%/+86.8pp`, `F10 +66.69%/+25.8pp` (all `stale=0`).
  - FAIL (3): `F3 -19.19%/+8.0pp` (positive excess; HS300 fell -27.2%), `F6 -43.90%/-25.4pp` (only negative-excess fold), `F7 -3.13%/+5.0pp` (positive excess; 2024 quant quake).

**2) Pure F71 + `past_only_v1` CNN-Transformer Retrain & Pure Blends (`scripts/research/run_f71_cnn_pipeline.py` -> `logs/exp_f71_pure_pipeline/summary_pure_f71.json`):**
- Checkpoints: `logs/walkforward_v2_halfyear_f71_pastonly/F{1..10}/run_s42/best_model.pth` (`--no-financial-features --context-membership past_only_v1 --no_cache`).
- Full-calendar preds: `logs/walkforward_v2_halfyear_f71_pastonly_fc/F{1..10}/preds.npz`.
- **10-fold real `backtest-core` summary**:
  - `cnn_f71`: `thr800` `3/10 pass` (`pos_exc=5/10`, `med_ann=-13.37%`, `med_exc=+1.66pp`, `med_mdd=19.93%`, `stale=1` on F8); `thr600` `4/10 pass` (`-8.18% / +9.45pp`). **Removing lookahead financials & future membership caused CNN to drop sharply vs F80 (`6/10` -> `3/10`).**
  - `ens_xgb71_cnn71_5050`: `thr800` `6/10 pass` (`pos_exc=7/10`, `med_ann=+5.08%`, `med_exc=+1.72pp`, `med_mdd=15.49%`, `stale=0`); `thr800_board_cap3` `6/10 pass` (`+8.20%`); `thr800_tax20` `6/10 pass` (`+4.79%`).
  - `ens_xgb71_cnn71_7030`: `thr800` `4/10 pass` (`+8.32% / -0.32pp`, `stale=1`); `thr1000` `6/10 pass` (`+7.34% / +6.32pp`).
  - `ens_3arch_f71_eq`: `thr800` `5/10 pass` (`pos_exc=6/10`, `med_ann=+10.84%`, `med_exc=+11.70pp`, `med_mdd=12.80%`, `stale=1`).
- **Key finding**: Pure `cnn_f71` (30–50% weight) dilutes `xgb_f71_exp` (`7/10, +58.81%`). Still check small CNN weights (`10%–20%`) vs `100% XGB` (`depth6_s42` / `seed_ens_3`) in Remaining Step 2.

### C. F80 Baseline Plateau Already Verified (`ens_mlp_xgbexp_cnn`, reference only)
- `logs/exp_plateau_scan/merged_plateau_grid.json` (`400..1200`): `thr=798..810` all `8/10 pass` (`+24.35..+25.34%`, `stale=1` on F8 `002089.SZ`), `thr=850..900` `7/10 pass`, `thr=1000..1100` `6–7/10 pass` (`stale=0`).
- `logs/exp_multiparam_plateau/multiparam_plateau.json`: `target_size` `30..200` at fixed `thr=800` all `8/10 pass` (`+25.34%`); `budget_fixed_nav` `8/10` (`+23.02%`); `board_cap_3` `8/10` (`+29.24%`); `stop_05_10` `8/10` (`+33.61%`, `8.09%` MDD); `stop_08_15` `8/10` (`10/10` `pos_exc`, `+28.65%`); `tax_20pct_stress` `8/10` (`+24.23%`); weight simplex around `(1/3,1/3,1/3)` spanned `5–8/10 pass`.

---

## 4. Remaining Work to Finish `/goal`

### Step 1: Finish & Read `exp_f71_hyperparam_plateau.py`
- Verify `logs/exp_f71_hyperparam_plateau/summary_hyperparam_plateau.json` is complete for all 10 folds (`F1..F10`).
- Compare `depth ∈ {4,6,8}`, `seed ∈ {42,123,2024}`, `seed_ens_3`, and `decay_half_life ∈ {365,547,None}` at `thr600` & `thr800` on real `backtest-core` (`pass`, `pos_exc`, `med_ann`, `med_exc`, `med_mdd`, `stale`).
- Decide the **Pure-F71 Winner Signal** (likely `seed_ens_3` or `depth6_s42`, depending on 10-fold results).

### Step 2: Comprehensive Pure-F71 + `past_only_v1` Broad Parameter Plateau Script
Create and run e.g. `scripts/research/exp_f71_winner_plateau.py` (modeled on `scripts/research/exp_multiparam_plateau.py`, reusing `FoldExecutionContext` per fold with `max_workers=2`) covering **directly on Pure F71** all remaining Goal #3 axes across `F1–F10`:
1. **Exit threshold plateau** (`target_size=100`, `sell_buffer = thr - 100`):
   `thr ∈ (400, 500, 600, 700, 750, 790, 795, 798, 800, 802, 805, 810, 850, 900, 1000, 1100, 1200)` on the pure-F71 winner (`seed_ens_3` or `depth6_s42`, or both for the `thr` curve!).
2. **`target_size` plateau** at fixed `thr=800`:
   `target_size ∈ (30, 50, 80, 100, 120, 150, 200)` with `sell_buffer = 800 - target_size`.
3. **Pure-F71 XGB+CNN small-weight simplex** (`thr800` & `thr600`):
   `(w_xgb, w_cnn) ∈ {(1.00, 0.00), (0.90, 0.10), (0.85, 0.15), (0.80, 0.20)}` (using pure-F71 XGB winner + `logs/walkforward_v2_halfyear_f71_pastonly_fc/{fold}/preds.npz`). Note we already have `(0.70, 0.30)`, `(0.50, 0.50)`, `(0.00, 1.00)` in `summary_pure_f71.json`.
4. **Execution / Risk / Dividend Tax stress** on the pure-F71 winner (`thr800`):
   - `budget_fixed_nav` (`buy_budget_denominator="fixed_nav"`)
   - `stop_05_10` (`stop_half=0.05, stop_full=0.10`), `stop_08_15`, `stop_10_20`
   - `board_cap_3` (`board_cap=3`), optionally `board_cap_2`
   - `tax_20pct_stress` (`dividend_tax_policy="cash_dividend_20pct_stress"`)
5. **Post-v2 `F11–F12` (`2025-10~2026-09`) on winner** (if winner is `seed_ens_3`, train & infer `F11`/`F12` on `logs/f71_pastonly_cache_2019_2026.npz` using `POST_V2_FOLDS` from `exp_f71_pastonly.py` and test baseline + `fixed_nav`, `board_cap_3`, `stop_08_15`, `tax_20pct_stress`; remember `F12` requires `"adjusted_fallback"` when raw hits `open=0.0` `ValueError`). Also train/eval `F11`/`F12` F71 CNN only if `w_cnn > 0` actually beats `w_xgb = 1.0`.

### Step 3: Official `walkforward_eval` 7-Point Neighborhood, `--summary` (#1–#9), and `ledger.jsonl` C3 Union Audit
Following `scripts/research/audit_round4_winner.py` on the final pure-F71 winner (`preds.npz` per fold with daily-centered-rank * `0.05`, ensuring exact schema matching `walkforward_eval`):
1. Run `walkforward_eval --fold-set v2 --train_protocol half_year --backtest --thresholds 790 795 798 800 802 805 810 --primary-threshold 800 --write-ledger --out-root <winner_7thr_dir>` for `F1..F10` (**do NOT pass `--target-only`**, because `walkforward_eval --summary` checks `evaluation_scope == "full_grid"` and expects `rolling` fields).
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.research.walkforward_eval --summary --fold-set v2 --train_protocol half_year --thresholds 790 795 798 800 802 805 810 --primary-threshold 800 --out-root <winner_7thr_dir>
   ```
   Record official `#1–#9` criteria + `stale_mark_count` across all 10 folds.
3. Run `python -m scripts.research.c3_union_from_ledger --ledger <winner_7thr_dir>/<fold>/ledger.jsonl` on `F1..F10` to confirm C3 peak occupied union `<= 10` (`validity == "ok"`).

### Step 4: Static Checks & Final Report
1. Run static checks inside `D:\code\cnn_full_20260905\exp-xgb-cnn-blend`:
   ```powershell
   .\.venv\Scripts\python.exe -m compileall -q scripts/research/
   .\.venv\Scripts\python.exe -m ruff check scripts/research/
   ```
   Fix any ruff/lint issues in the new `scripts/research/*.py` files created on `exp/xgb-cnn-blend`.
2. Re-read all final JSON / CLI outputs before writing the final summary.
3. Include all mandatory honesty disclosures:
   - `formal_execution_gate_passed = False` (`st_verification = "unverifiable"`, `roster` closed-world assumption)
   - Default `pretax` vs explicit `cash_dividend_20pct_stress` comparison
   - `F12` uses `price_basis="adjusted_fallback"` due to raw 2026 `open=0.0` anomaly
   - `F11–F12` (`2025-10~2026-09`) is a post-v2 dev sample within the `2026-09-30` parquet boundary, **not** unseen post-`2026-09-30` forward OOS.

---

## 5. Known Pitfalls to Avoid

- **Do not select models by RankIC**: `mlp_f71` had highest `F1–F10` RankIC (`0.1100`) yet worst real `backtest-core` outcome (`2/10 pass`, `-11.38%`, `stale=5`). Always judge by real `backtest-core` account metrics.
- **Avoid `pwsh` inline `-c '...'` with `\"` inside Python f-strings**: write scripts cleanly to files or extract variables outside f-strings.
- **Keep `D:\code\cnn_full_20260905\cnn` clean**: all work remains strictly in `D:\code\cnn_full_20260905\exp-xgb-cnn-blend`.
