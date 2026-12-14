import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from volmodels import *


# ── helpers ────────────────────────────────────────────────────────────────────

def garch_returns(n=1500, seed=1):
    # simulated GARCH(1,1) returns in %, so we know vol clusters
    np.random.seed(seed)
    sigma = np.zeros(n)
    r = np.zeros(n)
    sigma[0] = 1.0
    for i in range(1, n):
        sigma[i] = np.sqrt(0.05 + 0.08 * r[i-1]**2 + 0.88 * sigma[i-1]**2)
        r[i] = sigma[i] * np.random.randn()
    dates = pd.date_range(end="2024-01-01", periods=n, freq="B")
    return pd.Series(r, index=dates)


# ── target and naive forecast ──────────────────────────────────────────────────

class TestRealizedVol:

    def setup_method(self):
        self.r = garch_returns(300)

    def test_forward_rv_uses_next_21_days(self):
        # row t must be built from t+1 ... t+21, not including t
        fwd = forward_rv(self.r)
        t = 50
        manual = np.sqrt((self.r.iloc[t+1:t+22] ** 2).sum() * 252 / 21) / 100
        assert abs(fwd.iloc[t] - manual) < 1e-12

    def test_forward_rv_nan_at_end(self):
        # last 21 rows don't have a full future window
        fwd = forward_rv(self.r)
        assert fwd.iloc[-21:].isnull().all()
        assert fwd.iloc[-22:-21].notnull().all()

    def test_trailing_rv_uses_past_21_days(self):
        tr = trailing_rv(self.r)
        t = 50
        manual = np.sqrt((self.r.iloc[t-20:t+1] ** 2).sum() * 252 / 21) / 100
        assert abs(tr.iloc[t] - manual) < 1e-12

    def test_trailing_today_is_forward_21_days_ago(self):
        # same window, just labelled at different ends
        tr = trailing_rv(self.r)
        fwd = forward_rv(self.r)
        assert abs(tr.iloc[100] - fwd.iloc[79]) < 1e-12


# ── EWMA ───────────────────────────────────────────────────────────────────────

class TestEWMA:

    def test_recursion(self):
        r = garch_returns(200)
        e = ewma_vol(r, lam=0.94)
        var = (e * 100) ** 2 / 252
        # forecast at t = 0.94 * forecast at t-1 + 0.06 * r_t^2
        t = 120
        assert abs(var.iloc[t] - (0.94 * var.iloc[t-1] + 0.06 * r.iloc[t] ** 2)) < 1e-9

    def test_no_future_info(self):
        # changing tomorrow's return can't change today's forecast
        r = garch_returns(200)
        r2 = r.copy()
        r2.iloc[150] = 25.0
        assert ewma_vol(r).iloc[149] == ewma_vol(r2).iloc[149]
        assert ewma_vol(r).iloc[150] != ewma_vol(r2).iloc[150]


# ── GARCH ──────────────────────────────────────────────────────────────────────

class TestGARCH:

    def setup_method(self):
        self.r = garch_returns(1500)
        self.start = self.r.index[1200]

    def test_no_look_ahead(self):
        # forecast from the rolling function must match a model that never saw data after that day
        fc = garch_forecast(self.r, self.start, kind='gjr')
        day = self.r.index[1230]   # inside the 2nd refit block

        # params from the 2nd block were fit on data before index 1221
        fit = arch_model(self.r.iloc[:1221], mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='t').fit(disp='off')
        f = arch_model(self.r.loc[:day], mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='t') \
            .fix(fit.params).forecast(horizon=21, reindex=False)
        manual = np.sqrt(f.variance.iloc[-1].sum() * 252 / 21) / 100

        assert abs(fc.loc[day, 'vol'] - manual) < 1e-8

    def test_output_covers_test_period(self):
        fc = garch_forecast(self.r, self.start)
        assert fc.index[0] == self.start
        assert fc.index[-1] == self.r.index[-1]
        assert fc['vol'].notnull().all()

    def test_quantiles_are_left_tail(self):
        fc = garch_forecast(self.r, self.start, dist='skewt')
        assert (fc['q01'] < fc['q05']).all()
        assert (fc['q05'] < 0).all()

    def test_bad_kind(self):
        with pytest.raises(ValueError):
            garch_forecast(self.r, self.start, kind='egarch')


# ── HAR ────────────────────────────────────────────────────────────────────────

class TestHAR:

    def test_no_look_ahead(self):
        # wiping out everything after the first test day can't change that day's forecast
        r = garch_returns(1000)
        start = r.index[800]
        full, _ = har_forecast(r, start)

        cut = r.copy()
        cut.iloc[801:] = cut.iloc[801:] * 10
        cut_fc, _ = har_forecast(cut, start)
        assert abs(full.iloc[0] - cut_fc.iloc[0]) < 1e-12

    def test_positive(self):
        r = garch_returns(1000)
        fc, _ = har_forecast(r, r.index[800])
        assert (fc > 0).all()


# ── losses and tests ───────────────────────────────────────────────────────────

class TestLosses:

    def test_qlike_zero_when_perfect(self):
        a = pd.Series([0.1, 0.2, 0.3])
        assert np.allclose(qlike(a, a), 0)

    def test_qlike_punishes_under_more_than_over(self):
        # QLIKE is asymmetric: underpredicting vol is worse
        a = pd.Series([0.2])
        assert qlike(a, a * 0.5).iloc[0] > qlike(a, a * 1.5).iloc[0]

    def test_dm_sign(self):
        np.random.seed(0)
        good = pd.Series(np.random.rand(500) * 0.1)
        bad = good + 0.5
        stat, p = dm_test(good, bad)
        assert stat < 0 and p < 0.01

    def test_mz_perfect_forecast(self):
        np.random.seed(0)
        p = pd.Series(np.random.rand(500) * 0.3 + 0.1)
        a, b, r2, pval = mincer_zarnowitz(p, p)
        assert abs(a) < 1e-10 and abs(b - 1) < 1e-10


class TestVaRBacktests:

    def test_kupiec_exact_rate_passes(self):
        hits = pd.Series([1] * 10 + [0] * 990).astype(bool)
        lr, p = kupiec(hits, 0.01)
        assert lr < 1e-8 and p > 0.99

    def test_kupiec_too_many_fails(self):
        hits = pd.Series([1] * 40 + [0] * 960).astype(bool)
        lr, p = kupiec(hits, 0.01)
        assert p < 0.001

    def test_christoffersen_catches_clusters(self):
        # same number of breaches, all in a row vs spread out
        clustered = pd.Series([0] * 500 + [1] * 10 + [0] * 490).astype(bool)
        spread = pd.Series(([1] + [0] * 99) * 10).astype(bool)
        assert christoffersen(clustered)[1] < 0.01
        assert christoffersen(spread)[1] > 0.05


# ── RA-GARCH (my model) ────────────────────────────────────────────────────────

def ra_sim(n=3000, seed=3):
    # simulate from the model itself so we know the true params
    np.random.seed(seed)
    omega, alpha, beta, delta = 0.02, 0.15, 0.75, 0.10
    var = np.zeros(n)
    e = np.zeros(n)
    rng = np.zeros(n)
    var[0] = 1.0
    for t in range(n):
        if t > 0:
            var[t] = omega + beta * var[t-1] + alpha * e[t-1]**2 * (e[t-1] < 0) + delta * rng[t-1]
        e[t] = np.sqrt(var[t]) * np.random.standard_t(8) * np.sqrt(6 / 8)
        # range is a noisy but unbiased read of the day's variance
        rng[t] = var[t] * np.random.chisquare(4) / 4
    dates = pd.date_range(end="2024-01-01", periods=n, freq="B")
    return pd.Series(e, index=dates), pd.Series(rng, index=dates), (omega, alpha, beta, delta)


class TestRAGARCH:

    def test_filter_matches_loop(self):
        # lfilter version has to give the same thing as the plain recursion
        r, rng, params = ra_sim(300)
        omega, alpha, beta, delta = params
        e = r.values
        var = ra_filter(params, e, rng.values)
        manual = np.zeros(len(e) + 1)
        manual[0] = e.var()
        for t in range(1, len(e) + 1):
            manual[t] = omega + beta * manual[t-1] + alpha * e[t-1]**2 * (e[t-1] < 0) + delta * rng.values[t-1]
        np.testing.assert_allclose(var, manual, rtol=1e-10)

    def test_mle_recovers_params(self):
        r, rng, (omega, alpha, beta, delta) = ra_sim(3000)
        p = ra_fit(r, rng)
        assert p['converged']
        assert abs(p['alpha'] - alpha) < 0.08
        assert abs(p['beta'] - beta) < 0.1
        assert abs(p['delta'] - delta) < 0.08

    def test_multistep_matches_loop(self):
        omega, phi, var1 = 0.03, 0.97, 2.5
        manual = 0
        v = var1
        for k in range(21):
            manual += v
            v = omega + phi * v
        assert abs(ra_multistep(np.array([var1]), omega, phi)[0] - manual) < 1e-10

    def test_no_look_ahead(self):
        # blowing up returns after a forecast day can't change that day's forecast
        r, rng, _ = ra_sim(1500)
        start = r.index[1200]
        day = r.index[1230]
        full = ra_forecast(r, rng, start)

        r2, rng2 = r.copy(), rng.copy()
        r2.loc[r.index > day] *= 10
        rng2.loc[rng.index > day] *= 100
        cut = ra_forecast(r2, rng2, start)
        assert abs(full.loc[day, 'vol'] - cut.loc[day, 'vol']) < 1e-12
        assert abs(full.loc[day, 'var_1d'] - cut.loc[day, 'var_1d']) < 1e-12

    def test_up_days_dont_feed_in(self):
        # a big up day with no range should not move the forecast, a big down day should
        # checked on the last step: var[-1] vs omega + beta * var[-2]
        omega, beta = 0.02, 0.8
        params = (omega, 0.2, beta, 0.0)
        e = np.zeros(50)
        rng = np.zeros(50)
        e_up, e_dn = e.copy(), e.copy()
        e_up[-1], e_dn[-1] = 5.0, -5.0
        up = ra_filter(params, e_up, rng)
        dn = ra_filter(params, e_dn, rng)
        assert abs(up[-1] - (omega + beta * up[-2])) < 1e-12
        assert abs(dn[-1] - (omega + beta * dn[-2] + 0.2 * 25)) < 1e-12

    def test_range_var(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="B")
        c = pd.Series([100.0, 101.0, 99.0], index=idx)
        o = pd.Series([100.0, 100.5, 100.0], index=idx)
        hi = pd.Series([101.0, 102.0, 100.5], index=idx)
        lo = pd.Series([99.0, 100.0, 98.5], index=idx)
        rv = range_var(o, hi, lo, c)
        assert len(rv) == 2 and (rv > 0).all()
        # day 2 = overnight gap^2 + GK
        gk = 0.5 * np.log(102 / 100) ** 2 - (2 * np.log(2) - 1) * np.log(101 / 100.5) ** 2
        on = np.log(100.5 / 100) ** 2
        assert abs(rv.iloc[0] - (on + gk) * 1e4) < 1e-10
