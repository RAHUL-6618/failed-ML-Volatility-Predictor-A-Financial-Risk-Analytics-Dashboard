# Statistical Volatility Predictor
### My own RA-GARCH model vs GARCH / GJR-GARCH / HAR-RV / EWMA / VIX

Predicts how volatile a stock will be (next day and next 21 trading days) and uses that for 1 day VaR.
I built my own model, RA-GARCH, and tested it out of sample against the standard models on SPY, AAPL, MSFT, JPM and XOM.

Main result, on a 2023-2026 holdout that wasn't used to pick the model (pooled across 5 tickers, Diebold-Mariano p < 0.05):

| Horizon | Standard models RA-GARCH beats |
|---|---|
| 1 day | Naive, EWMA, GARCH, GJR (all 4) |
| 21 days | Naive, EWMA. Tied with GARCH and HAR, loses to GJR |

---

## Why I rebuilt this

The first version of this repo used XGBoost and got R2 0.95. Looked great, but most of it was yesterday's vol predicting today's vol (Lag_Volatility_1 was ~96% of feature importance) and the target overlapped the features by 20 out of 21 days. A naive "next month = last month" forecast beat it on MSE for every ticker.

So in this version:
- target is realized vol over the next 21 days (t+1 to t+21), not the trailing window
- built my own statistical model and compared it to the standard ones
- every comparison uses a Diebold-Mariano test, not just "my number is lower"

Old writeup is in `docs/ML_v1_README.md`.

---

## Data

Yahoo Finance daily OHLC, 2010 to Dec 2026. VIX pulled too as a benchmark.
Test period is Jan 2018 onwards, around 2200 days. Includes COVID, 2022 rate hikes and the 2025 selloff.

SPY returns have excess kurtosis of 12.2 and skew of -0.55. Ljung-Box on squared returns has p of 0, so vol clusters. That's why GARCH.

---

## My model: RA-GARCH (Range-Asymmetric GARCH)

```
var(t+1) = omega + beta * var(t) + alpha * e(t)^2 * [e(t) < 0] + delta * RNG(t)

RNG(t) = overnight gap^2 + Garman-Klass(open, high, low, close)
```

Where the idea came from:
- When I fit GJR-GARCH on SPY, alpha came out ~0 and gamma 0.28. Up days add basically nothing to future vol, only down days do. So my model only lets down days in as return shocks
- One squared close to close return is a very noisy read of how volatile a day was. The day's high/low range has a lot more info in it, so I added it as a second input
- First version used only the intraday range and did worse (SPY QLIKE 0.508). Turned out overnight gaps are 41% of SPY's variance, so they had to go into RNG too

How it's built:
- my own maximum likelihood code with Student-t errors (scipy optimizer), not the arch package
- the variance recursion runs through `scipy.signal.lfilter` so a full refit takes well under a second
- multi day forecasts use the persistence implied by the fitted params: phi = beta + alpha * E[down shock] + delta * E[range]
- VaR uses the empirical quantiles of the model's own past standardized residuals (filtered historical simulation), no distribution assumed

Full sample SPY fit: alpha 0.224, beta 0.746, delta 0.135, nu 6.3.

---

## Models compared

| Model | Details |
|---|---|
| Naive | next 21d vol = last 21d vol |
| EWMA | RiskMetrics, lambda 0.94 |
| GARCH(1,1) | Student-t errors |
| GJR-GARCH | extra term for down days, skewed-t errors |
| HAR-RV | Corsi 2009, regression on daily, weekly, monthly realized variance |
| RA-GARCH | mine, see above |
| VIX | benchmark only |

All GARCH type models and HAR get refit every 21 days on an expanding window. Between refits the params stay fixed but the forecast still updates every day. No model sees data after the forecast date, there are tests for this.

---

## Results: next day (SPY)

This is the horizon VaR uses. Loss is QLIKE against the next day's squared return.

| Model | QLIKE 1d | RA-GARCH vs this, DM | p-value |
|---|---|---|---|
| Naive | 1.067 | -5.05 | <0.001 |
| EWMA | 1.019 | -4.16 | <0.001 |
| GARCH(1,1) | 0.927 | -3.46 | <0.001 |
| GJR-GARCH | 0.913 | -2.06 | 0.039 |
| RA-GARCH | 0.874 | - | - |

RA-GARCH is the best 1 day forecaster and beats every standard model significantly, including GJR.

---

## Results: next 21 days (SPY)

| Model | QLIKE | DM vs Naive | p-value | RA-GARCH vs this, p | MZ beta | Bias |
|---|---|---|---|---|---|---|
| Naive | 0.734 | - | - | <0.001 | 0.46 | -0.002 |
| EWMA | 0.684 | -1.07 | 0.29 | 0.008 | 0.50 | 0.003 |
| GARCH(1,1) | 0.433 | -3.45 | 0.001 | 0.30 | 0.60 | 0.019 |
| GJR-GARCH | 0.422 | -3.20 | 0.001 | 0.26 | 0.57 | 0.026 |
| HAR-RV | 0.470 | -3.03 | 0.003 | 0.59 | 0.88 | 0.006 |
| RA-GARCH | 0.452 | -3.45 | 0.001 | - | 0.55 | 0.019 |
| VIX | 0.434 | -2.92 | 0.004 | 0.63 | 0.79 | 0.035 |

QLIKE (Patton 2011) is the main loss, lower is better. DM test uses Newey-West errors since the 21 day targets overlap. MZ beta comes from regressing actual on forecast, 1 is ideal.

- At 21 days RA-GARCH beats naive and EWMA clearly, but it's statistically tied with GARCH, GJR, HAR and VIX. GJR has the lowest number but the gap isn't significant
- the 1 day edge fades out because the multi day forecast relies on phi, and on SPY phi hits the 0.999 cap, so the forecast mean reverts too slowly
- HAR is still the only unbiased one (Mincer-Zarnowitz p = 0.59)
- VIX is ~3.5 vol points above realized on average (variance risk premium)

![SPY forecast vs actual](imgs/spy_forecast_vs_actual.png)

---

## Single stocks (21 day QLIKE)

Each ticker has its own fit.

| Ticker | Naive | EWMA | GJR | HAR | RA-GARCH | RA vs GJR p |
|---|---|---|---|---|---|---|
| SPY | 0.734 | 0.684 | 0.422 | 0.470 | 0.452 | 0.26 |
| AAPL | 0.383 | 0.337 | 0.251 | 0.292 | 0.249 | 0.77 |
| MSFT | 0.426 | 0.375 | 0.293 | 0.354 | 0.280 | 0.62 |
| JPM | 0.513 | 0.495 | 0.333 | 0.378 | 0.345 | 0.11 |
| XOM | 0.266 | 0.261 | 0.240 | 0.265 | 0.260 | 0.44 |

RA-GARCH is lowest on AAPL and MSFT, GJR on SPY, JPM and XOM. None of the RA vs GJR differences are significant. Both beat naive on 4 of 5 (not XOM, its vol follows oil more than its own past).

---

## VaR backtest (1 day)

SPY:

| Model | Level | Expected | Breaches | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|
| GJR, Student-t | 99% | 22 | 39 | 0.002 | 0.71 |
| GJR, skewed-t | 99% | 22 | 32 | 0.058 | 0.48 |
| RA-GARCH | 99% | 22 | 25 | 0.60 | 0.28 |
| Historical sim (250d) | 99% | 22 | 42 | <0.001 | 0.001 |
| GJR, Student-t | 95% | 112 | 160 | <0.001 | 0.65 |
| GJR, skewed-t | 95% | 112 | 136 | 0.027 | 0.64 |
| RA-GARCH | 95% | 112 | 124 | 0.27 | 0.44 |
| Historical sim (250d) | 95% | 112 | 128 | 0.14 | <0.001 |

p above 0.05 = pass. Kupiec checks the number of breaches, Christoffersen checks if they come in clusters.

All 5 tickers, 95% and 99% (10 tests each):

| Model | Passed both tests |
|---|---|
| GJR, skewed-t | 6 / 10 |
| RA-GARCH | 8 / 10 |

- RA-GARCH is the only model that passes both tests at both levels on SPY
- GJR with plain Student-t had too many breaches because the residuals have skew of -0.95. Skewed-t helped. RA-GARCH avoids the problem by using its own residual quantiles instead of a distribution
- Historical sim gets the count close but breaches cluster, it's too slow when vol jumps
- RA-GARCH fails on MSFT at both levels (141 and 34 breaches)

![VaR 2020](imgs/var_2020.png)

---

## Model search + holdout test

I tried 8 versions of my own models to find one that beats the standard ones. Trying lots of models on the same data and keeping the winner is how you fool yourself, so I split the test period:
- 2018-2022: development, used to pick the model
- 2023-2026: holdout, used once at the end for the chosen model only

Losses are averaged across all 5 tickers each day before the DM test. With 21 day overlapping targets a single ticker has only ~60 independent months, pooling gives more power.

**Development 2018-2022, pooled 21d QLIKE** (p-values vs each standard model, negative = the standard model was better)

| Model | QLIKE | vs Naive | vs EWMA | vs GARCH | vs GJR | vs HAR |
|---|---|---|---|---|---|---|
| GJR (standard) | 0.376 | | | | | |
| **RA-GARCH** | 0.382 | 0.001 | 0.029 | 0.78 | -0.49 | 0.25 |
| Combo RA-GARCH + HAR-RNG | 0.383 | <0.001 | 0.010 | 0.76 | -0.70 | 0.13 |
| GARCH (standard) | 0.386 | | | | | |
| RA-CGARCH (2 component) | 0.425 | <0.001 | 0.005 | -0.21 | -0.23 | 0.65 |
| HAR-RNG (QLIKE fit) | 0.425 | 0.005 | 0.009 | -0.28 | -0.33 | 0.15 |
| RA-GARCH (21d loss fit) | 0.426 | 0.003 | 0.006 | -0.20 | -0.26 | 0.47 |
| log HAR-RNG | 0.430 | 0.006 | 0.009 | -0.24 | -0.30 | 0.32 |
| HAR (standard) | 0.442 | | | | | |
| LHAR-RNG (QLIKE fit) | 0.457 | 0.016 | 0.059 | -0.02 | -0.07 | -0.44 |
| HAR-RNG | 0.457 | 0.086 | 0.098 | -0.17 | -0.22 | -0.24 |
| EWMA (standard) | 0.541 | | | | | |
| Naive (standard) | 0.568 | | | | | |

What the candidates are:
- **HAR-RNG**: HAR but on range variance instead of squared returns, fitted by OLS, OLS in logs, or by minimising QLIKE directly. LHAR adds down-day leverage terms
- **RA-GARCH (21d loss fit)**: same model but params chosen to minimise the 21 day loss instead of max likelihood. Overfit, worse
- **RA-CGARCH**: 2 component version (fast + slow vol). Slow part ended up near a random walk, worse
- **Combo**: average of RA-GARCH and HAR-RNG

RA-GARCH was the best of mine on dev, so that's the one that went to the holdout.

**Holdout 2023-2026, RA-GARCH vs standard models, pooled across 5 tickers**

| Horizon | Standard model | Theirs | RA-GARCH | DM | p-value | Beaten? |
|---|---|---|---|---|---|---|
| 1 day | Naive | 1.715 | 1.589 | -4.82 | <0.001 | yes |
| 1 day | EWMA | 1.658 | 1.589 | -3.55 | <0.001 | yes |
| 1 day | GARCH | 1.626 | 1.589 | -3.07 | 0.002 | yes |
| 1 day | GJR | 1.612 | 1.589 | -2.53 | 0.012 | yes |
| 21 days | Naive | 0.330 | 0.233 | -2.87 | 0.004 | yes |
| 21 days | EWMA | 0.286 | 0.233 | -2.08 | 0.038 | yes |
| 21 days | GARCH | 0.227 | 0.233 | 0.75 | 0.45 | tie |
| 21 days | HAR | 0.235 | 0.233 | -0.12 | 0.90 | tie |
| 21 days | GJR | 0.220 | 0.233 | 2.34 | 0.019 | no, GJR better |

- 1 day: beats all 4 standard models, and it did on the dev period too (pooled p 0.011 vs GJR), so it's not a one off
- 21 days: beats Naive and EWMA, ties GARCH and HAR. GJR is significantly better at this horizon
- none of the 8 versions I tried beat GARCH, GJR or HAR at 21 days, even on the dev period

Also tried earlier: range without overnight gaps (SPY 21d QLIKE 0.508, much worse), and 3 other ways to estimate the multi day persistence. None helped.

---

## Limitations

- In-sample log likelihood on SPY is slightly lower than GJR skewed-t (-5241.6 vs -5237.0), RA uses a symmetric t. The out of sample 1 day result goes the other way
- phi hits the 0.999 cap on SPY, so 21 day forecasts mean revert too slowly. The 2 component version didn't fix it
- 99% VaR went to -28% in March 2020 when the worst day was -12%, overreacts after crashes like GJR does
- Realized vol target is from close to close returns. Intraday data would give a cleaner target
- FOMC and earnings days aren't modelled

---

## Files

- `Statistical_Vol.ipynb` - full analysis
- `volmodels.py` - RA-GARCH, the standard models, rolling backtest, loss functions and stat tests
- `model_search.py` - every model I tried, dev / holdout split, writes `results/`
- `results/` - model search and holdout tables
- `test_statistical.py` - 25 tests incl. look-ahead checks, MLE recovering known params on simulated data
- `Project_3.ipynb`, `test.py`, `test_project_3.py`, `volatility_model.joblib` - old XGBoost version

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook Statistical_Vol.ipynb
pytest test_statistical.py -v
python model_search.py      # ~3 min
```

---

## Stack

Python, Pandas, NumPy, SciPy, arch, statsmodels, numba, Matplotlib, yfinance

Papers used: Bollerslev 1986, Glosten-Jagannathan-Runkle 1993, Garman-Klass 1980, Hansen 1994, Barone-Adesi et al. 1999 (FHS), Corsi 2009, Patton 2011, Diebold-Mariano 1995, Kupiec 1995, Christoffersen 1998
