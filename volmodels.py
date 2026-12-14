import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats, signal, special, optimize


H = 21  # forecast horizon, trading days


def get_returns(close):
    # daily log returns in %, arch fits better on this scale
    r = np.log(close / close.shift(1)) * 100
    return r.dropna()


def forward_rv(r, h=H):
    # target: realized vol over the NEXT h days (t+1 ... t+h), annualized
    # zero-mean squared returns, same thing GARCH is forecasting
    r2 = r ** 2
    fwd = r2[::-1].rolling(h).sum()[::-1].shift(-1)
    return np.sqrt(fwd * 252 / h) / 100


def trailing_rv(r, h=H):
    # naive forecast: next month looks like last month
    r2 = r ** 2
    return np.sqrt(r2.rolling(h).sum() * 252 / h) / 100


def ewma_vol(r, lam=0.94):
    # RiskMetrics: var_t+1 = lam * var_t + (1 - lam) * r_t^2
    # forecast is flat, so this is also the h-day forecast
    var = np.zeros(len(r))
    var[0] = r.iloc[:H].var()
    r2 = (r ** 2).values
    for t in range(1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r2[t - 1]
    # var[t] uses info up to t-1, shift so row t = forecast made at close of t
    var = pd.Series(var, index=r.index).shift(-1)
    var.iloc[-1] = lam * var.iloc[-2] + (1 - lam) * r2[-1]
    return np.sqrt(var * 252) / 100


def garch_forecast(r, start, refit_every=21, kind='garch', dist='t', h=H):
    # rolling out of sample GARCH forecasts
    # params re-estimated every `refit_every` days on all data up to that day,
    # in between the params are frozen but the filter keeps updating with new returns
    if kind == 'garch':
        am = arch_model(r, mean='Constant', vol='GARCH', p=1, q=1, dist=dist)
    elif kind == 'gjr':
        am = arch_model(r, mean='Constant', vol='GARCH', p=1, o=1, q=1, dist=dist)
    else:
        raise ValueError(kind)

    start_i = r.index.get_loc(start)
    vol_h = []
    var_1d = []
    q05 = []
    q01 = []
    mus = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        res = am.fit(last_obs=r.index[i], disp='off')
        fc = res.forecast(horizon=h, start=r.index[i], reindex=False)
        v = fc.variance.iloc[:end_i - i]
        vol_h.append(np.sqrt(v.sum(axis=1) * 252 / h) / 100)
        var_1d.append(v['h.01'])
        # 5% and 1% quantiles of the fitted error distribution (unit variance)
        dist_params = res.params[am.distribution.parameter_names()]
        q = am.distribution.ppf([0.05, 0.01], dist_params)
        q05.append(pd.Series(q[0], index=v.index))
        q01.append(pd.Series(q[1], index=v.index))
        mus.append(pd.Series(res.params['mu'], index=v.index))

    # forecast made at close of day t is stored on row t
    out = pd.DataFrame({
        'vol': pd.concat(vol_h),
        'var_1d': pd.concat(var_1d),
        'q05': pd.concat(q05),
        'q01': pd.concat(q01),
        'mu': pd.concat(mus),
    })
    return out


def har_features(r):
    # Corsi (2009) HAR-RV: daily, weekly, monthly realized variance
    rv_d = r ** 2 * 252 / 1e4
    x = pd.DataFrame({
        'rv_d': rv_d,
        'rv_w': rv_d.rolling(5).mean(),
        'rv_m': rv_d.rolling(22).mean(),
    })
    return x


def har_forecast(r, start, refit_every=21, h=H):
    # regress next-month realized variance on d/w/m variance, expanding window
    x = har_features(r)
    y = forward_rv(r, h) ** 2
    start_i = r.index.get_loc(start)
    preds = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        # only use rows whose target was fully known on day i (no look-ahead)
        train = pd.concat([x, y.rename('y')], axis=1).iloc[:i - h].dropna()
        ols = sm.OLS(train['y'], sm.add_constant(train[['rv_d', 'rv_w', 'rv_m']])).fit()
        xt = sm.add_constant(x.iloc[i:end_i], has_constant='add')
        p = ols.predict(xt)
        preds.append(np.sqrt(p.clip(lower=1e-6)))
    return pd.concat(preds), ols


# ---- loss functions / tests ----

def qlike(actual_vol, pred_vol):
    # Patton (2011): robust to noise in the realized vol proxy
    a = actual_vol ** 2
    p = pred_vol ** 2
    return a / p - np.log(a / p) - 1


def mse_var(actual_vol, pred_vol):
    return (actual_vol ** 2 - pred_vol ** 2) ** 2


def dm_test(loss_a, loss_b, lags=H - 1):
    # Diebold-Mariano with Newey-West errors (targets overlap by h-1 days)
    # negative stat => model a has lower loss than model b
    d = (loss_a - loss_b).dropna()
    ols = sm.OLS(d.values, np.ones(len(d))).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    return ols.tvalues[0], ols.pvalues[0]


def mincer_zarnowitz(actual_vol, pred_vol, lags=H - 1):
    # actual = a + b * pred, unbiased forecast => a = 0, b = 1
    df = pd.concat([actual_vol, pred_vol], axis=1).dropna()
    df.columns = ['a', 'p']
    ols = sm.OLS(df['a'], sm.add_constant(df['p'])).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    wald = ols.wald_test('const = 0, p = 1', scalar=True)
    return ols.params['const'], ols.params['p'], ols.rsquared, float(wald.pvalue)


def kupiec(breaches, alpha):
    # unconditional coverage: is the breach rate = alpha?
    n = len(breaches)
    x = int(breaches.sum())
    pi = x / n
    if x == 0:
        lr = -2 * n * np.log(1 - alpha)
    else:
        lr = -2 * ((n - x) * np.log(1 - alpha) + x * np.log(alpha)
                   - (n - x) * np.log(1 - pi) - x * np.log(pi))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen(breaches):
    # independence: do breaches cluster?
    b = breaches.astype(int).values
    n00 = n01 = n10 = n11 = 0
    for prev, cur in zip(b[:-1], b[1:]):
        if prev == 0 and cur == 0: n00 += 1
        elif prev == 0 and cur == 1: n01 += 1
        elif prev == 1 and cur == 0: n10 += 1
        else: n11 += 1
    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(p, a, b):
        # a * log(1-p) + b * log(p), safe at p = 0 or 1
        out = 0
        if a: out += a * np.log(1 - p)
        if b: out += b * np.log(p)
        return out

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return lr, 1 - stats.chi2.cdf(lr, 1)


# ---- my model: Range-Asymmetric GARCH (RA-GARCH) ----
#
# var_t+1 = omega + beta * var_t + alpha * e_t^2 * [e_t < 0] + delta * GK_t
#
# - only down days feed the return shock (GJR fit on SPY gave alpha ~ 0, so up days add nothing)
# - GK_t is a range variance: overnight gap^2 + Garman-Klass from today's open/high/low/close,
#   a much less noisy read of today's vol than one squared close-to-close return
#   (overnight gaps are ~40% of SPY's variance so they have to be in there)
# - fit by my own MLE with Student-t errors, VaR from the model's own past residuals (FHS)

def garman_klass(o, hi, lo, c):
    # open to close range variance in %^2, same units as the returns
    gk = 0.5 * np.log(hi / lo) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return gk * 1e4


def range_var(o, hi, lo, c):
    # overnight gap^2 + Garman-Klass, close to close variance from the full OHLC
    overnight = (np.log(o / c.shift(1)) * 100) ** 2
    return (overnight + garman_klass(o, hi, lo, c)).dropna()


def ra_filter(params, e, rng):
    # returns var with len(e) + 1 rows: var[t] is the variance of day t given info up to t-1,
    # var[-1] is the forecast for the day after the data ends
    omega, alpha, beta, delta = params
    x = alpha * e ** 2 * (e < 0) + delta * rng
    u = omega + x
    var = np.empty(len(e) + 1)
    var[0] = e.var()
    # var[t] = beta * var[t-1] + u[t-1], a linear recursion so lfilter does it in C
    var[1:], _ = signal.lfilter([1], [1, -beta], u, zi=[beta * var[0]])
    return var


def ra_negloglik(theta, r, rng):
    mu, omega, alpha, beta, delta, nu = theta
    e = r - mu
    var = ra_filter((omega, alpha, beta, delta), e, rng)[:-1]
    if (var <= 0).any():
        return 1e10
    # standardized Student-t log likelihood
    ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)
          - 0.5 * np.log(np.pi * (nu - 2)) - 0.5 * np.log(var)
          - (nu + 1) / 2 * np.log(1 + e ** 2 / (var * (nu - 2))))
    return -ll.sum()


def ra_fit(r, rng):
    r = np.asarray(r)
    rng = np.asarray(rng)
    x0 = [r.mean(), 0.02, 0.10, 0.85, 0.05, 6.0]
    bounds = [(-1, 1), (1e-6, 2), (0, 1), (0, 0.999), (0, 2), (2.1, 50)]
    opt = optimize.minimize(ra_negloglik, x0, args=(r, rng), method='L-BFGS-B', bounds=bounds)
    mu, omega, alpha, beta, delta, nu = opt.x

    e = r - mu
    var = ra_filter((omega, alpha, beta, delta), e, rng)[:-1]
    z = e / np.sqrt(var)
    # for multi step forecasts we need E[e^2 * 1(e<0)] and E[rng] in terms of var
    # phi is capped at 0.999, it can hit 1 on some tickers (forecast then barely mean reverts)
    s_neg = np.mean(e ** 2 * (e < 0) / var)
    kappa = np.mean(rng / var)
    phi = min(beta + alpha * s_neg + delta * kappa, 0.999)

    return {'mu': mu, 'omega': omega, 'alpha': alpha, 'beta': beta, 'delta': delta, 'nu': nu,
            'phi': phi, 'q05': np.quantile(z, 0.05), 'q01': np.quantile(z, 0.01),
            'loglik': -opt.fun, 'converged': opt.success}


def ra_multistep(var1, omega, phi, h=H):
    # var_t+k = omega + phi * var_t+k-1 for k >= 2, summed over k = 1..h
    k = np.arange(h)
    path = omega * (1 - phi ** k) / (1 - phi) + np.outer(var1, phi ** k)
    return path.sum(axis=1)


def ra_forecast(r, rng, start, refit_every=21, h=H):
    # same rolling setup as garch_forecast: refit every 21 days on data before that day
    start_i = r.index.get_loc(start)
    rv = r.values
    rngv = rng.reindex(r.index).values
    out = []
    for i in range(start_i, len(r), refit_every):
        end_i = min(i + refit_every, len(r))
        p = ra_fit(rv[:i], rngv[:i])
        # var[t+1] only uses data up to t, so filtering the whole series is fine
        var = ra_filter((p['omega'], p['alpha'], p['beta'], p['delta']), rv - p['mu'], rngv)
        var1 = var[i + 1:end_i + 1]
        tot = ra_multistep(var1, p['omega'], p['phi'], h)
        out.append(pd.DataFrame({
            'vol': np.sqrt(tot * 252 / h) / 100,
            'var_1d': var1,
            'q05': p['q05'],
            'q01': p['q01'],
            'mu': p['mu'],
        }, index=r.index[i:end_i]))
    return pd.concat(out)
