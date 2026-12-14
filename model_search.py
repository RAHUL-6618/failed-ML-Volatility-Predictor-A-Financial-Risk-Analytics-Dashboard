# Model search: every statistical model I tried, vs the standard ones.
#
# To avoid picking a model that just got lucky on the test data:
#   2018-2022 = development period, used to choose the model
#   2023-2026 = holdout, only looked at once at the end for the chosen model
#
# Run: python model_search.py   (takes ~5 min, writes results/*.csv)

import os
import time
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
import warnings
from numba import njit
from scipy import optimize, special
warnings.filterwarnings('ignore')

from volmodels import *

DEV_END = '2022-12-31'
HOLDOUT = '2023-01-01'
tickers = ['SPY', 'AAPL', 'MSFT', 'JPM', 'XOM']
STANDARD = ['Naive', 'EWMA', 'GARCH', 'GJR', 'HAR']


# ---- candidate 1: HAR on range variance, a few ways of fitting it ----

def har_rng_features(r, rng):
    neg = (r ** 2) * (r < 0)
    return pd.DataFrame({
        'rng_d': rng,
        'rng_w': rng.rolling(5).mean(),
        'rng_m': rng.rolling(22).mean(),
        'neg_d': neg,                      # leverage terms (LHAR)
        'neg_w': neg.rolling(5).mean(),
    })


def direct_forecast(r, X, cols, start, kind='lin', refit_every=21, h=H):
    # regress next 21d average variance on today's features, expanding window
    # kind: 'lin' = OLS, 'log' = OLS in logs, 'qlike' = log-linear fitted by minimising QLIKE
    y = (forward_rv(r, h) * 100) ** 2 / 252
    start_i = r.index.get_loc(start)
    out = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        train = pd.concat([X[cols], y.rename('y')], axis=1).iloc[:i - h].dropna()
        if kind != 'lin':
            train = train[(train > 0).all(axis=1)]
        Xt = X[cols].iloc[i:end_i]

        if kind == 'lin':
            ols = sm.OLS(train['y'], sm.add_constant(train[cols])).fit()
            p = ols.predict(sm.add_constant(Xt, has_constant='add')).clip(lower=1e-4)
        elif kind == 'log':
            ols = sm.OLS(np.log(train['y']), sm.add_constant(np.log(train[cols]))).fit()
            p = np.exp(ols.predict(sm.add_constant(np.log(Xt.clip(lower=1e-6)), has_constant='add')) + 0.5 * ols.mse_resid)
        else:
            A = np.column_stack([np.ones(len(train)), np.log(train[cols].values)])
            yy = train['y'].values
            b0 = np.linalg.lstsq(A, np.log(yy), rcond=None)[0]
            b = optimize.minimize(lambda b: np.mean(yy / np.exp(A @ b) + A @ b), b0, method='BFGS').x
            At = np.column_stack([np.ones(len(Xt)), np.log(Xt.clip(lower=1e-6).values)])
            p = pd.Series(np.exp(At @ b), index=Xt.index)
        out.append(p)
    return np.sqrt(pd.concat(out) * 252) / 100


# ---- candidate 2: RA-GARCH fitted on the 21 day loss instead of the likelihood ----

def h21_sum(var1, lr, phi, h=H):
    k = np.arange(h)
    return h * lr + np.outer(var1 - lr, phi ** k).sum(axis=1)


def h21_loss(theta, e, rng, y, ok):
    omega, alpha, beta, delta, lr, phi = theta
    var = ra_filter((omega, alpha, beta, delta), e, rng)[1:]
    tot = h21_sum(var[ok], lr, phi)
    if (tot <= 0).any():
        return 1e6
    return np.mean(y[ok] / tot - np.log(y[ok] / tot) - 1)


def ra_h21_forecast(r, rng, start, refit_every=21):
    start_i = r.index.get_loc(start)
    rv = r.values
    rngv = rng.reindex(r.index).values
    out = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        p = ra_fit(rv[:i], rngv[:i])
        e = rv[:i] - p['mu']
        y = (forward_rv(pd.Series(rv[:i])).values * 100) ** 2 * H / 252
        ok = ~np.isnan(y)
        ok[:250] = False
        x0 = [p['omega'], p['alpha'], p['beta'], p['delta'], np.mean(e ** 2), min(p['phi'], 0.99)]
        bounds = [(1e-6, 2), (0, 1), (0, 0.999), (0, 2), (0.01, 20), (0.5, 0.999)]
        th = optimize.minimize(h21_loss, x0, args=(e, rngv[:i], y, ok), method='L-BFGS-B', bounds=bounds).x
        var = ra_filter(th[:4], rv - p['mu'], rngv)
        tot = h21_sum(var[i + 1:end_i + 1], th[4], th[5])
        out.append(pd.Series(np.sqrt(tot * 252 / H) / 100, index=r.index[i:end_i]))
    return pd.concat(out)


# ---- candidate 3: two component RA-GARCH (fast + slow vol, Engle-Lee style) ----
#
# news(t) = w * 2 e^2 [e<0] + (1-w) * RNG / kappa      (scaled so E[news] ~ var)
# q(t+1)   = omega + rho * q(t) + phi * (news(t) - var(t))          slow part
# var(t+1) = q(t+1) + alpha * (news(t) - q(t)) + beta * (var(t) - q(t))   fast part

@njit(cache=True)
def cgarch_filter(m, omega, rho, phi, alpha, beta, v0):
    n = len(m)
    var = np.empty(n + 1)
    q = np.empty(n + 1)
    var[0] = v0
    q[0] = v0
    for t in range(n):
        q[t + 1] = omega + rho * q[t] + phi * (m[t] - var[t])
        var[t + 1] = q[t + 1] + alpha * (m[t] - q[t]) + beta * (var[t] - q[t])
        if var[t + 1] < 1e-6:
            var[t + 1] = 1e-6
    return var, q


def cgarch_news(e, rng, w, kappa):
    return w * 2 * e ** 2 * (e < 0) + (1 - w) * rng / kappa


def cgarch_negloglik(th, r, rng, kappa):
    mu, omega, rho, phi, alpha, beta, w, nu = th
    if alpha + beta >= rho or rho >= 1:
        return 1e10
    e = r - mu
    var = cgarch_filter(cgarch_news(e, rng, w, kappa), omega, rho, phi, alpha, beta, e.var())[0][:-1]
    ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * np.log(var) - (nu + 1) / 2 * np.log(1 + e ** 2 / (var * (nu - 2))))
    return -ll.sum()


def cgarch_forecast(r, rng, start, refit_every=21, h=H):
    start_i = r.index.get_loc(start)
    rv = r.values
    rngv = rng.reindex(r.index).values
    out = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        ri, gi = rv[:i], rngv[:i]
        kappa = gi.mean() / np.mean((ri - ri.mean()) ** 2)
        v = ri.var()
        bounds = [(-1, 1), (1e-7, 2), (0.5, 0.9999), (0, 0.5), (0, 0.8), (0, 0.98), (0, 1), (2.1, 50)]
        best = None
        for x0 in ([ri.mean(), v * 0.01, 0.99, 0.03, 0.1, 0.75, 0.5, 6], [ri.mean(), v * 0.005, 0.995, 0.05, 0.2, 0.6, 0.7, 6]):
            o = optimize.minimize(cgarch_negloglik, x0, args=(ri, gi, kappa), method='L-BFGS-B', bounds=bounds)
            if best is None or o.fun < best.fun:
                best = o
        mu, omega, rho, phi, alpha, beta, w, nu = best.x
        e = rv - mu
        var, q = cgarch_filter(cgarch_news(e, rngv, w, kappa), omega, rho, phi, alpha, beta, np.var(ri - mu))
        v1, q1 = var[i + 1:end_i + 1], q[i + 1:end_i + 1]
        # slow part mean reverts at rho, fast part at alpha + beta
        k = np.arange(h)
        q_lr = omega / (1 - rho)
        tot = (q_lr + np.outer(q1 - q_lr, rho ** k) + np.outer(v1 - q1, (alpha + beta) ** k)).sum(axis=1)
        out.append(pd.Series(np.sqrt(tot * 252 / h) / 100, index=r.index[i:end_i]))
    return pd.concat(out)


# ---- run everything ----

def pooled_loss(forecasts, model, period):
    # average QLIKE across the 5 tickers each day, more data = more power for the DM test
    return pd.concat({tk: qlike(f['Actual'], f[model]).loc[period] for tk, f in forecasts.items()}, axis=1).mean(axis=1)


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    raw = yf.download(tickers + ['^VIX'], start='2010-01-01', auto_adjust=True, progress=False)
    close = raw['Close'].dropna()

    forecasts = {}
    one_day = {}
    for tk in tickers:
        t0 = time.time()
        r = get_returns(close[tk])
        st = r.loc['2018-01-01':].index[0]
        rng = range_var(raw['Open'][tk], raw['High'][tk], raw['Low'][tk], close[tk]).reindex(r.index)
        X = har_rng_features(r, rng)
        har_cols = ['rng_d', 'rng_w', 'rng_m']
        lev_cols = har_cols + ['neg_d', 'neg_w']

        g11 = garch_forecast(r, st, kind='garch')
        gjr = garch_forecast(r, st, kind='gjr', dist='skewt')
        ra = ra_forecast(r, rng, st)

        f = pd.DataFrame({
            'Actual': forward_rv(r),
            # standard models
            'Naive': trailing_rv(r),
            'EWMA': ewma_vol(r),
            'GARCH': g11['vol'],
            'GJR': gjr['vol'],
            'HAR': har_forecast(r, st)[0],
            # mine
            'RA-GARCH': ra['vol'],
            'RA-GARCH (21d loss fit)': ra_h21_forecast(r, rng, st),
            'RA-CGARCH (2 component)': cgarch_forecast(r, rng, st),
            'HAR-RNG': direct_forecast(r, X, har_cols, st, 'lin'),
            'log HAR-RNG': direct_forecast(r, X, har_cols, st, 'log'),
            'HAR-RNG (QLIKE fit)': direct_forecast(r, X, har_cols, st, 'qlike'),
            'LHAR-RNG (QLIKE fit)': direct_forecast(r, X, lev_cols, st, 'qlike'),
        }).loc[st:]
        f['Combo RA-GARCH + HAR-RNG'] = np.sqrt((f['RA-GARCH'] ** 2 + f['HAR-RNG (QLIKE fit)'] ** 2) / 2)
        forecasts[tk] = f.dropna()

        # 1 day ahead variance forecasts
        o = pd.DataFrame({
            'Naive': (f['Naive'] * 100) ** 2 / 252,
            'EWMA': (f['EWMA'] * 100) ** 2 / 252,
            'GARCH': g11['var_1d'],
            'GJR': gjr['var_1d'],
            'RA-GARCH': ra['var_1d'],
            'r2': r.shift(-1) ** 2,
        }).loc[st:]
        one_day[tk] = o.dropna()
        print(tk, "done in", round(time.time() - t0), "s")

    mine = [c for c in forecasts['SPY'].columns if c not in STANDARD + ['Actual']]

    # step 1: pick a model on 2018-2022 only
    rows = []
    dev = slice(None, DEV_END)
    for m in mine:
        L = pooled_loss(forecasts, m, dev)
        row = {'Model': m, 'QLIKE (pooled)': L.mean()}
        for s in STANDARD:
            t, p = dm_test(L, pooled_loss(forecasts, s, dev))
            row[f'vs {s}'] = p if t < 0 else -p    # negative p = the standard model was better
        rows.append(row)
    for s in STANDARD:
        rows.append({'Model': s + ' (standard)', 'QLIKE (pooled)': pooled_loss(forecasts, s, dev).mean()})
    search = pd.DataFrame(rows).sort_values('QLIKE (pooled)')
    search.to_csv('results/model_search_dev.csv', index=False)
    print("\nDEV 2018-2022, pooled 21d QLIKE, DM p-values (negative = standard model better):")
    print(search.round(4).to_string(index=False))

    best = search[~search['Model'].str.contains('standard')].iloc[0]['Model']
    print("\nChosen on dev:", best)

    # step 2: holdout, chosen model only
    hold = slice(HOLDOUT, None)
    rows = []
    L = pooled_loss(forecasts, best, hold)
    for s in STANDARD:
        t, p = dm_test(L, pooled_loss(forecasts, s, hold))
        rows.append({'Horizon': '21 days', 'Standard model': s, 'Theirs': pooled_loss(forecasts, s, hold).mean(),
                     best: L.mean(), 'DM stat': t, 'p-value': p, 'Mine better': t < 0 and p < 0.05})

    loss_1d = {m: pd.concat({tk: (o['r2'] / o[m] + np.log(o[m])).loc[hold] for tk, o in one_day.items()}, axis=1).mean(axis=1)
               for m in ['Naive', 'EWMA', 'GARCH', 'GJR', 'RA-GARCH']}
    for s in ['Naive', 'EWMA', 'GARCH', 'GJR']:
        t, p = dm_test(loss_1d['RA-GARCH'], loss_1d[s], lags=5)
        rows.append({'Horizon': '1 day', 'Standard model': s, 'Theirs': loss_1d[s].mean(),
                     best: loss_1d['RA-GARCH'].mean(), 'DM stat': t, 'p-value': p, 'Mine better': t < 0 and p < 0.05})

    holdout = pd.DataFrame(rows)
    holdout.to_csv('results/holdout.csv', index=False)
    print("\nHOLDOUT 2023-2026, pooled across 5 tickers:")
    print(holdout.round(4).to_string(index=False))
