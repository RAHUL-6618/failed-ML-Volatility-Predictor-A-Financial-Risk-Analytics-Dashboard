import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats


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
