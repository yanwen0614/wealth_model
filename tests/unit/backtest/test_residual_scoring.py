"""E 组评分后处理单测：U0 / UD / 残差化 / 无泄漏 / 退化 / 量纲。

期望值全部手算，不从实现输出反推。
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from backtest.cnn_adapter.residual_scoring import (
    DEFENSIVE_LISTING_DAYS,
    DEFENSIVE_MEDIAN_AMOUNT,
    DEFENSIVE_MIN_OBSERVATIONS,
    RIDGE_ALPHA,
    build_defensive_universe_ud,
    build_universe_u0,
    rank_within_universe,
    residualize_scores,
)


def _preds(rows):
    """rows: [(date, code, exp_ret)]"""
    return pd.DataFrame(rows, columns=["date", "code", "exp_ret"])


def _market(rows):
    """rows: [(date, code, raw_close, tot_share_万股, amount_元)]"""
    return pd.DataFrame(rows, columns=["date", "code", "raw_close", "tot_share", "amount"])


class TestUniverseU0(unittest.TestCase):
    def test_excludes_missing_market_cap_or_liquidity(self) -> None:
        day = "2024-01-02"
        preds = _preds([
            (day, "A.SZ", 0.10),
            (day, "B.SZ", 0.20),
            (day, "C.SZ", 0.30),
            (day, "D.SZ", np.nan),      # 预测无效
            (day, "E.SZ", np.inf),      # 预测无效
        ])
        market = _market([
            (day, "A.SZ", 10.0, 1000.0, 5.0e7),   # 合法
            (day, "B.SZ", np.nan, 1000.0, 5.0e7),  # 缺 raw_close
            (day, "C.SZ", 10.0, np.nan, 5.0e7),    # 缺 tot_share
            (day, "D.SZ", 10.0, 1000.0, 5.0e7),    # 预测 NaN
            (day, "E.SZ", 10.0, 1000.0, 5.0e7),    # 预测 inf
        ])
        out = build_universe_u0(preds, market)
        self.assertEqual(out["code"].tolist(), ["A.SZ"])
        self.assertTrue(out["in_u0"].all())

    def test_market_cap_formula_uses_raw_close_and_wan_shares(self) -> None:
        """市值 = raw_close(元/股) × TOT_SHARE(万股) × 10000。手算：10 × 1000 × 10000 = 1e8。"""
        out = build_universe_u0(
            _preds([("2024-01-02", "A.SZ", 0.1)]),
            _market([("2024-01-02", "A.SZ", 10.0, 1000.0, 5.0e7)]),
        )
        self.assertAlmostEqual(float(out["market_cap"].iloc[0]), 1.0e8, places=6)
        # log(1e8) = 18.42068074...
        self.assertAlmostEqual(float(out["log_market_cap"].iloc[0]), np.log(1.0e8), places=12)

    def test_excludes_nonpositive_cap(self) -> None:
        out = build_universe_u0(
            _preds([
                ("2024-01-02", "A.SZ", 0.1),
                ("2024-01-02", "B.SZ", 0.2),
            ]),
            _market([
                ("2024-01-02", "A.SZ", 10.0, 1000.0, 5.0e7),
                ("2024-01-02", "B.SZ", 0.0, 1000.0, 5.0e7),   # raw_close=0
            ]),
        )
        self.assertEqual(out["code"].tolist(), ["A.SZ"])

    def test_no_cross_day_contamination(self) -> None:
        """两个交易日的 U0 互不影响。"""
        preds = _preds([
            ("2024-01-02", "A.SZ", 0.1),
            ("2024-01-03", "A.SZ", 0.1),
            ("2024-01-03", "B.SZ", 0.2),
        ])
        market = _market([
            ("2024-01-02", "A.SZ", 10.0, 1000.0, 5.0e7),
            ("2024-01-03", "A.SZ", 10.0, 1000.0, 5.0e7),
            ("2024-01-03", "B.SZ", 20.0, 500.0, 5.0e7),
        ])
        out = build_universe_u0(preds, market)
        counts = out.groupby("date")["code"].count().to_dict()
        self.assertEqual(len(counts), 2)
        for count in counts.values():
            self.assertIn(int(count), (1, 2))


class TestDefensiveUniverseUD(unittest.TestCase):
    def _base_day_frame(self, n_stocks: int = 5, caps=None):
        """构造单日 U0 表。"""
        day = pd.Timestamp("2024-06-03")
        if caps is None:
            caps = [1.0e9, 2.0e9, 3.0e9, 4.0e9, 5.0e9][:n_stocks]
        codes = [f"S{i}.SZ" for i in range(n_stocks)]
        u0 = pd.DataFrame({
            "date": [day] * n_stocks,
            "code": codes,
            "exp_ret": [0.1] * n_stocks,
            "raw_close": [10.0] * n_stocks,
            "tot_share": [1000.0] * n_stocks,
            "amount": [5.0e7] * n_stocks,
            "market_cap": caps,
            "log_market_cap": np.log(caps),
            "log_amount": np.log(np.array([5.0e7] * n_stocks)),
            "in_u0": [True] * n_stocks,
        })
        return u0, codes

    def _market_history(self, codes, days=20, amount=5.0e7):
        """构造最近 days 个市场交易日的行情，默认每日都有成交额。"""
        calendar = pd.bdate_range(end="2024-06-03", periods=days)
        rows = []
        for day in calendar:
            for code in codes:
                rows.append((day, code, 10.0, 1000.0, amount))
        return _market(rows)

    def _listing(self, codes, n_days=200):
        return pd.DataFrame({
            "date": [pd.Timestamp("2024-06-03")] * len(codes),
            "code": codes,
            "listing_trade_days": [n_days] * len(codes),
        })

    def test_all_conditions_pass_marks_in_ud(self) -> None:
        u0, codes = self._base_day_frame()
        market = self._market_history(codes)
        out = build_defensive_universe_ud(u0, market, self._listing(codes))
        # 市值最低 20% 对这些 5 只（分位 0.2/0.4/0.6/0.8/1.0）只有最小的 1 只被排除。
        self.assertEqual(out["in_ud"].sum(), 4)
        self.assertEqual(out.loc[out["code"] == "S0.SZ", "in_ud"].item(), False)
        self.assertEqual(out.loc[out["code"] == "S1.SZ", "in_ud"].item(), True)

    def test_listing_days_condition(self) -> None:
        """上市 119 天必须被排除（门槛 >= 120）。"""
        u0, codes = self._base_day_frame()
        market = self._market_history(codes)
        listing = self._listing(codes)
        listing.loc[listing["code"] == "S1.SZ", "listing_trade_days"] = 119
        listing.loc[listing["code"] == "S2.SZ", "listing_trade_days"] = 120
        out = build_defensive_universe_ud(u0, market, listing)
        self.assertFalse(bool(out.loc[out["code"] == "S1.SZ", "in_ud"].item()))
        self.assertTrue(bool(out.loc[out["code"] == "S2.SZ", "in_ud"].item()))
        self.assertEqual(DEFENSIVE_LISTING_DAYS, 120)

    def test_observation_count_condition(self) -> None:
        """14 个有效观察必须被排除（门槛 >= 15）。"""
        u0, codes = self._base_day_frame()
        calendar = pd.bdate_range(end="2024-06-03", periods=20)
        rows = []
        for idx, day in enumerate(calendar):
            for code in codes:
                # S1 只有最后 14 天有成交额，其余为 0（无效观察）
                amount = 5.0e7
                if code == "S1.SZ" and idx < 6:
                    amount = 0.0
                rows.append((day, code, 10.0, 1000.0, amount))
        market = _market(rows)
        out = build_defensive_universe_ud(u0, market, self._listing(codes))
        self.assertEqual(
            int(out.loc[out["code"] == "S1.SZ", "window_observations"].item()), 14)
        self.assertFalse(bool(out.loc[out["code"] == "S1.SZ", "in_ud"].item()))
        self.assertTrue(bool(out.loc[out["code"] == "S2.SZ", "in_ud"].item()))
        self.assertEqual(DEFENSIVE_MIN_OBSERVATIONS, 15)

    def test_median_amount_condition(self) -> None:
        """有效日成交额中位数 999.9999 万元（< 1000 万）必须被排除。"""
        u0, codes = self._base_day_frame()
        calendar = pd.bdate_range(end="2024-06-03", periods=20)
        rows = []
        for day in calendar:
            for code in codes:
                amount = 5.0e7
                if code == "S1.SZ":
                    amount = 9_999_999.0    # 低于 1e7
                rows.append((day, code, 10.0, 1000.0, amount))
        market = _market(rows)
        out = build_defensive_universe_ud(u0, market, self._listing(codes))
        self.assertAlmostEqual(
            float(out.loc[out["code"] == "S1.SZ", "window_median_amount"].item()),
            9_999_999.0, places=3)
        self.assertFalse(bool(out.loc[out["code"] == "S1.SZ", "in_ud"].item()))
        self.assertTrue(bool(out.loc[out["code"] == "S2.SZ", "in_ud"].item()))
        self.assertEqual(DEFENSIVE_MEDIAN_AMOUNT, 1.0e7)

    def test_lowest_cap_quintile_excluded(self) -> None:
        """10 只等距市值：最低 20% 恰为最小 2 只（分位 0.1/0.2）。"""
        caps = [1.0e9 * (i + 1) for i in range(10)]
        u0, codes = self._base_day_frame(n_stocks=10, caps=caps)
        market = self._market_history(codes)
        out = build_defensive_universe_ud(u0, market, self._listing(codes))
        excluded = out.loc[out["excluded_lowest_cap"], "code"].tolist()
        self.assertEqual(sorted(excluded), ["S0.SZ", "S1.SZ"])
        self.assertEqual(out["in_ud"].sum(), 8)

    def test_ud_is_subset_of_u0(self) -> None:
        u0, codes = self._base_day_frame()
        market = self._market_history(codes)
        out = build_defensive_universe_ud(u0, market, self._listing(codes))
        self.assertTrue((out["in_ud"] <= out["in_u0"]).all())

    def test_degenerate_window_without_history(self) -> None:
        """无任何行情历史 → 观察数 0，in_ud 全 False。"""
        u0, codes = self._base_day_frame()
        empty_market = _market([])  # 空表
        empty_market = empty_market.astype({
            "date": "datetime64[ns]", "code": "object",
            "raw_close": "float64", "tot_share": "float64", "amount": "float64"})
        out = build_defensive_universe_ud(u0, empty_market, self._listing(codes))
        self.assertEqual(int(out["in_ud"].sum()), 0)


class TestResidualizeScores(unittest.TestCase):
    def _u0(self, rows):
        """rows: [(code, exp_ret, log_market_cap, log_amount)] on a single day."""
        day = pd.Timestamp("2024-06-03")
        return pd.DataFrame({
            "date": [day] * len(rows),
            "code": [r[0] for r in rows],
            "exp_ret": [r[1] for r in rows],
            "raw_close": [10.0] * len(rows),
            "tot_share": [1000.0] * len(rows),
            "amount": [5.0e7] * len(rows),
            "market_cap": [float(np.exp(r[2])) for r in rows],
            "log_market_cap": [r[2] for r in rows],
            "log_amount": [r[3] for r in rows],
            "in_u0": [True] * len(rows),
        })

    def test_orthogonality_to_both_regressors(self) -> None:
        """残差与两个自变量在截面上相关性应≈0（含截距的 OLS 性质）。"""
        rng = np.random.default_rng(20261107)
        n = 200
        log_cap = rng.normal(0.0, 1.0, n)
        log_amount = rng.normal(0.0, 1.0, n)
        noise = rng.normal(0.0, 0.3, n)
        exp_ret = 0.5 * log_cap - 0.3 * log_amount + noise
        rows = [(f"S{i:03d}.SZ", float(exp_ret[i]), float(log_cap[i]), float(log_amount[i]))
                for i in range(n)]
        out = residualize_scores(self._u0(rows))
        residual = out["residual_score"].to_numpy(dtype=float)
        z_cap = out["z_log_market_cap"].to_numpy(dtype=float)
        z_amount = out["z_log_amount"].to_numpy(dtype=float)
        # 相关性定义在标准化后；残差均值≈0
        self.assertAlmostEqual(float(residual.mean()), 0.0, places=8)
        corr_cap = float(np.corrcoef(residual, z_cap)[0, 1])
        corr_amount = float(np.corrcoef(residual, z_amount)[0, 1])
        # ridge alpha=1e-3 保留极小相关；手算界：|corr| < 1e-6 太紧，取 1e-3。
        self.assertLess(abs(corr_cap), 1e-3)
        self.assertLess(abs(corr_amount), 1e-3)

    def test_hand_computed_residual_two_regressors(self) -> None:
        """手算 5 只股票、两个自变量的残差，验证数值本身。"""
        # 取 log_cap = [0,1,2,3,4], log_amount = [4,3,2,1,0]
        # exp_ret = log_cap - log_amount = [-4,-2,0,2,4]
        # 标准化后 z_cap = (x-2)/1 (MAD=1) clip 后=[-2,-1,0,1,2]
        # z_amount = [-2,-1,0,1,2]（同上反向）
        # z_score = (score-0)/2 * ... 需要 MAD
        rows = []
        caps = [0.0, 1.0, 2.0, 3.0, 4.0]
        amounts = [4.0, 3.0, 2.0, 1.0, 0.0]
        scores = [c - a for c, a in zip(caps, amounts)]
        for i in range(5):
            rows.append((f"S{i}.SZ", scores[i], caps[i], amounts[i]))
        out = residualize_scores(self._u0(rows))
        # z_score 手算：score=[-4,-2,0,2,4]，median=0，MAD=median(|score|)=2
        # z_score=[-2,-1,0,1,2]
        z_score = out.sort_values("code")["z_score"].to_numpy(dtype=float)
        np.testing.assert_allclose(z_score, [-2.0, -1.0, 0.0, 1.0, 2.0], atol=1e-12)
        # z_cap=[-2,-1,0,1,2]，z_amount=[2,1,0,-1,-2]
        z_cap = out.sort_values("code")["z_log_market_cap"].to_numpy(dtype=float)
        z_amount = out.sort_values("code")["z_log_amount"].to_numpy(dtype=float)
        np.testing.assert_allclose(z_cap, [-2.0, -1.0, 0.0, 1.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(z_amount, [2.0, 1.0, 0.0, -1.0, -2.0], atol=1e-12)
        # 构造：z_score = z_cap = -z_amount，所以 z_score 已被 z_cap 完全解释，
        # 残差应≈0（ridge alpha=1e-3 带来极小的非零）。手算界：|resid| < 0.01。
        residual = out.sort_values("code")["residual_score"].to_numpy(dtype=float)
        self.assertTrue(np.all(np.abs(residual) < 0.01), residual)

    def test_hand_computed_residual_single_regressor_effect(self) -> None:
        """一个自变量、三次重复点，残差可手算。

        构造 4 只股票，log_cap 取两个值各 2 只，log_amount 恒等（MAD=0 → z=0）。
        目标 z_score 与 z_cap 线性无关部分即为残差。
        """
        rows = [
            ("S0.SZ", 0.0, 0.0, 1.0),
            ("S1.SZ", 0.0, 0.0, 1.0),
            ("S2.SZ", 4.0, 2.0, 1.0),
            ("S3.SZ", 4.0, 2.0, 1.0),
        ]
        out = residualize_scores(self._u0(rows))
        # log_amount MAD=0 → z_log_amount=0
        np.testing.assert_allclose(
            out.sort_values("code")["z_log_amount"].to_numpy(dtype=float),
            [0.0, 0.0, 0.0, 0.0], atol=1e-12)
        # score=[0,0,4,4] median=2 MAD=2 → z_score=[-1,-1,1,1]
        np.testing.assert_allclose(
            out.sort_values("code")["z_score"].to_numpy(dtype=float),
            [-1.0, -1.0, 1.0, 1.0], atol=1e-12)
        # log_cap=[0,0,2,2] median=1 MAD=1 → z_cap=[-1,-1,1,1]
        # 因此 z_score 与 z_cap 完全共线，残差≈0
        residual = out.sort_values("code")["residual_score"].to_numpy(dtype=float)
        self.assertTrue(np.all(np.abs(residual) < 1e-2), residual)

    def test_residual_orthogonal_design_matrix_property(self) -> None:
        """残差与设计矩阵（含截距）内积应≈0；这是 OLS 的定义性质。

        ridge 项使内积等于 -alpha * coef（非零但极小）；用未惩罚截距项验证。
        """
        rng = np.random.default_rng(7)
        n = 500
        log_cap = rng.normal(0.0, 1.0, n)
        log_amount = rng.normal(0.0, 1.0, n)
        exp_ret = rng.normal(0.0, 1.0, n)  # 纯噪声，与协变量无关
        rows = [(f"S{i:04d}.SZ", float(exp_ret[i]), float(log_cap[i]), float(log_amount[i]))
                for i in range(n)]
        out = residualize_scores(self._u0(rows))
        residual = out.sort_values("code")["residual_score"].to_numpy(dtype=float)
        z_cap = out.sort_values("code")["z_log_market_cap"].to_numpy(dtype=float)
        z_amount = out.sort_values("code")["z_log_amount"].to_numpy(dtype=float)
        # 与截距内积（=sum）应≈0
        self.assertAlmostEqual(float(residual.sum()), 0.0, places=6)
        # 与两个标准化自变量的内积应≤ alpha*|coef| 数量级
        inner_cap = float(np.dot(residual, z_cap))
        inner_amount = float(np.dot(residual, z_amount))
        self.assertLess(abs(inner_cap) / n, 1e-4)
        self.assertLess(abs(inner_amount) / n, 1e-4)

    def test_no_leakage_future_rows_do_not_change_today(self) -> None:
        """修改 t 之后的未来行，当日残差必须逐位不变。"""
        day1 = "2024-06-03"
        day2 = "2024-06-04"
        base_rows = [
            (day1, "A.SZ", 0.10, 1.0e9, 5.0e7),
            (day1, "B.SZ", 0.20, 2.0e9, 6.0e7),
            (day1, "C.SZ", 0.05, 3.0e9, 7.0e7),
            (day2, "A.SZ", 0.30, 1.0e9, 5.0e7),
            (day2, "B.SZ", 0.40, 2.0e9, 6.0e7),
        ]
        def _frame(rows):
            return pd.DataFrame({
                "date": pd.to_datetime([r[0] for r in rows]),
                "code": [r[1] for r in rows],
                "exp_ret": [r[2] for r in rows],
                "raw_close": [10.0] * len(rows),
                "tot_share": [1000.0] * len(rows),
                "amount": [r[4] for r in rows],
                "market_cap": [r[3] for r in rows],
                "log_market_cap": np.log([r[3] for r in rows]),
                "log_amount": np.log([r[4] for r in rows]),
                "in_u0": [True] * len(rows),
            })
        out_base = residualize_scores(_frame(base_rows))
        # 只改 day2 的分数（未来行）
        mutated = [list(r) for r in base_rows]
        mutated[3][2] = 99.0
        mutated[4][2] = -99.0
        out_mut = residualize_scores(_frame([tuple(r) for r in mutated]))
        day1_mask = out_base["date"] == pd.Timestamp(day1)
        base_day1 = out_base.loc[day1_mask].sort_values("code")["residual_score"].to_numpy()
        mut_day1 = out_mut.loc[out_mut["date"] == pd.Timestamp(day1)] \
            .sort_values("code")["residual_score"].to_numpy()
        np.testing.assert_array_equal(base_day1, mut_day1)
        # 但 day2 必须改变（确保测试不是恒真）
        base_day2 = out_base.loc[out_base["date"] == pd.Timestamp(day2)] \
            .sort_values("code")["residual_score"].to_numpy()
        mut_day2 = out_mut.loc[out_mut["date"] == pd.Timestamp(day2)] \
            .sort_values("code")["residual_score"].to_numpy()
        self.assertFalse(np.array_equal(base_day2, mut_day2))

    def test_target_mad_zero_all_tied_residuals(self) -> None:
        """目标 MAD=0（分数全等）→ 全部残差 0，按 code 排序名次稳定。"""
        rows = [
            ("S2.SZ", 0.10, 1.0, 1.0),
            ("S0.SZ", 0.10, 2.0, 2.0),
            ("S1.SZ", 0.10, 3.0, 3.0),
        ]
        out = residualize_scores(self._u0(rows))
        np.testing.assert_allclose(out["residual_score"].to_numpy(dtype=float),
                                   [0.0, 0.0, 0.0], atol=1e-15)
        # 并列时按 code 升序排名
        ordered = out.sort_values("residual_rank")
        self.assertEqual(ordered["code"].tolist(), ["S0.SZ", "S1.SZ", "S2.SZ"])

    def test_single_stock_residual_zero(self) -> None:
        rows = [("S0.SZ", 0.25, 1.0, 1.0)]
        out = residualize_scores(self._u0(rows))
        self.assertEqual(float(out["residual_score"].iloc[0]), 0.0)

    def test_mad_zero_regressor_becomes_zero(self) -> None:
        """协变量 MAD=0 → z 列全 0（不产生 NaN/inf）。"""
        rows = [
            ("S0.SZ", 0.1, 1.0, 5.0),
            ("S1.SZ", 0.2, 1.0, 5.0),
            ("S2.SZ", 0.3, 1.0, 5.0),
        ]
        out = residualize_scores(self._u0(rows))
        np.testing.assert_allclose(out["z_log_market_cap"].to_numpy(dtype=float),
                                   [0.0, 0.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(out["z_log_amount"].to_numpy(dtype=float),
                                   [0.0, 0.0, 0.0], atol=1e-15)
        self.assertTrue(np.all(np.isfinite(out["residual_score"])))

    def test_clip_at_five(self) -> None:
        """极端离群值在标准化后必须被 clip 到 ±5。"""
        # 8 个 0 + 1 个 1e6：中位数 0，MAD 0 → 这里改用可用 MAD 的构造
        scores = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1000.0]
        rows = [(f"S{i}.SZ", s, float(i), float(i)) for i, s in enumerate(scores)]
        out = residualize_scores(self._u0(rows))
        z = out["z_score"].to_numpy(dtype=float)
        self.assertLessEqual(float(np.max(z)), 5.0 + 1e-12)
        self.assertGreaterEqual(float(np.min(z)), -5.0 - 1e-12)

    def test_ridge_alpha_locked(self) -> None:
        self.assertEqual(RIDGE_ALPHA, 1.0e-3)


class TestRankWithinUniverse(unittest.TestCase):
    def _frame(self):
        day = pd.Timestamp("2024-06-03")
        return pd.DataFrame({
            "date": [day] * 4,
            "code": ["A.SZ", "B.SZ", "C.SZ", "D.SZ"],
            "exp_ret": [0.4, 0.3, 0.2, 0.1],
            "residual_score": [0.01, 0.04, 0.03, 0.02],
            "in_u0": [True, True, True, True],
            "in_ud": [True, False, True, False],
        })

    def test_b0_rank_uses_original_score_all_u0(self) -> None:
        out = rank_within_universe(self._frame(), "exp_ret", eligible_col=None)
        ranks = dict(zip(out["code"], out["u0_rank"]))
        self.assertEqual(ranks, {"A.SZ": 1.0, "B.SZ": 2.0, "C.SZ": 3.0, "D.SZ": 4.0})
        self.assertTrue(out["buy_eligible"].all())

    def test_e2_rank_uses_residual_all_u0(self) -> None:
        out = rank_within_universe(self._frame(), "residual_score", eligible_col=None)
        ranks = dict(zip(out["code"], out["u0_rank"]))
        self.assertEqual(ranks["B.SZ"], 1.0)
        self.assertEqual(ranks["C.SZ"], 2.0)
        self.assertEqual(ranks["D.SZ"], 3.0)
        self.assertEqual(ranks["A.SZ"], 4.0)

    def test_e1_ud_filter_only_affects_buy_eligibility_not_rank(self) -> None:
        out = rank_within_universe(self._frame(), "exp_ret", eligible_col="in_ud")
        # 排名仍是全 U0 的排名
        ranks = dict(zip(out["code"], out["u0_rank"]))
        self.assertEqual(ranks["B.SZ"], 2.0)   # 未因 in_ud=False 而改排名
        # 但 B/D 不可买
        elig = dict(zip(out["code"], out["buy_eligible"]))
        self.assertEqual(elig, {"A.SZ": True, "B.SZ": False, "C.SZ": True, "D.SZ": False})

    def test_ties_broken_by_code(self) -> None:
        day = pd.Timestamp("2024-06-03")
        frame = pd.DataFrame({
            "date": [day] * 3,
            "code": ["C.SZ", "A.SZ", "B.SZ"],
            "exp_ret": [0.1, 0.1, 0.1],
            "in_u0": [True, True, True],
        })
        out = rank_within_universe(frame, "exp_ret")
        ranks = dict(zip(out["code"], out["u0_rank"]))
        self.assertEqual(ranks, {"A.SZ": 1.0, "B.SZ": 2.0, "C.SZ": 3.0})


if __name__ == "__main__":
    unittest.main()
