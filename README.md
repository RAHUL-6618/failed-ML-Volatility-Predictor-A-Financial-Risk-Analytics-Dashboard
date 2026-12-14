# Statistical Volatility Predictor
### GARCH / GJR-GARCH / HAR-RV volatility forecasting

Predicts how volatile a stock will be over the next 21 trading days and uses that for 1 day VaR.
Tested out of sample on SPY, AAPL, MSFT, JPM and XOM.

---

## Why I rebuilt this

The first version of this repo used XGBoost and got R2 0.95. Looked great, but most of it was yesterday's vol predicting today's vol (Lag_Volatility_1 was ~96% of feature importance) and the target overlapped the features by 20 out of 21 days. A naive "next month = last month" forecast beat it on MSE for every ticker.

So in this version:
- target is realized vol over the next 21 days (t+1 to t+21), not the trailing window
- switched to the models made for vol clustering: EWMA, GARCH(1,1), GJR-GARCH, HAR-RV
- every model is compared against the naive forecast with a Diebold-Mariano test

Old writeup is in `docs/ML_v1_README.md`.

---

## Data

Yahoo Finance daily prices, 2010 to Dec 2026. VIX pulled too as a benchmark.
Test period is Jan 2018 onwards, around 2200 days. Includes COVID, 2022 rate hikes and the 2025 selloff.

SPY returns have excess kurtosis of 12.2 and skew of -0.55. Ljung-Box on squared returns has p of 0, so vol clusters. That's why GARCH.

---

## Models

| Model | Details |
|---|---|
| Naive | next 21d vol = last 21d vol |
| EWMA | RiskMetrics, lambda 0.94 |
| GARCH(1,1) | Student-t errors |
| GJR-GARCH | extra term for down days, skewed-t errors |
| HAR-RV | Corsi 2009, regression on daily, weekly, monthly realized variance |
| VIX | benchmark only |

GARCH and HAR get refit every 21 days on an expanding window. Between refits the params stay fixed but the forecast still updates every day. Models never see data after the forecast date, I wrote tests to check this.

GJR fit on full SPY data: gamma 0.28 and alpha basically 0, so almost all the vol reaction comes from down days. Persistence 0.974, a vol shock takes about 26 days to halve.

---

## Results (SPY, out of sample)

| Model | QLIKE | DM vs Naive | p-value | MZ beta | Bias |
|---|---|---|---|---|---|
| Naive | 0.734 | - | - | 0.46 | -0.002 |
| EWMA | 0.684 | -1.07 | 0.29 | 0.50 | 0.003 |
| GARCH(1,1) | 0.433 | -3.45 | 0.001 | 0.60 | 0.019 |
| GJR-GARCH | 0.422 | -3.20 | 0.001 | 0.57 | 0.026 |
| HAR-RV | 0.470 | -3.03 | 0.003 | 0.88 | 0.006 |
| VIX | 0.434 | -2.92 | 0.004 | 0.79 | 0.035 |

QLIKE (Patton 2011) is the main loss, lower is better. DM test uses Newey-West errors since the 21 day targets overlap, negative means better than naive. MZ beta comes from regressing actual on forecast, 1 is ideal.

- GJR-GARCH has 42% lower QLIKE than naive
- GJR and VIX are basically tied (DM p = 0.61), not bad for a model that only uses past returns
- HAR is the only one that's unbiased (Mincer-Zarnowitz p = 0.59) and has the lowest MSE
- VIX is ~3.5 vol points above realized on average (variance risk premium)
- EWMA isn't significantly better than naive

![SPY forecast vs actual](imgs/spy_forecast_vs_actual.png)

---

## Single stocks

v1 used SPY weights on every ticker, which is why it kept underpredicting high vol stocks. Now each ticker has its own fit.

| Ticker | Naive | EWMA | GJR | HAR | GJR vs Naive p |
|---|---|---|---|---|---|
| SPY | 0.734 | 0.684 | 0.422 | 0.470 | 0.001 |
| AAPL | 0.383 | 0.337 | 0.251 | 0.292 | <0.001 |
| MSFT | 0.426 | 0.375 | 0.293 | 0.354 | <0.001 |
| JPM | 0.513 | 0.495 | 0.333 | 0.378 | 0.006 |
| XOM | 0.266 | 0.261 | 0.240 | 0.265 | 0.18 |

GJR has the lowest QLIKE on all 5, significant on 4. XOM is the one that doesn't work, probably because its vol follows oil more than its own past returns.

---

## VaR backtest (SPY, 1 day)

| Model | Level | Expected | Breaches | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|
| GJR, Student-t | 99% | 22 | 39 | 0.002 | 0.71 |
| GJR, skewed-t | 99% | 22 | 32 | 0.058 | 0.48 |
| Historical sim (250d) | 99% | 22 | 42 | <0.001 | 0.001 |
| GJR, Student-t | 95% | 112 | 160 | <0.001 | 0.65 |
| GJR, skewed-t | 95% | 112 | 136 | 0.027 | 0.64 |
| Historical sim (250d) | 95% | 112 | 128 | 0.14 | <0.001 |

p above 0.05 = pass. Kupiec checks the number of breaches, Christoffersen checks if they come in clusters.

- With Student-t errors there were too many breaches. The residuals had skew of -0.95 and a symmetric t can't handle that. Skewed-t fixed the 99% level
- Historical sim gets the 95% count right but the breaches cluster, it's too slow when vol jumps
- GARCH breaches don't cluster at either level
- 95% skewed-t still breaches a bit too often

![VaR 2020](imgs/var_2020.png)

---

## Limitations

- GJR overreacts after big drops. 99% VaR went to -25% in March 2020 when the worst day was -12%. On average it forecasts too high
- 95% VaR still fails Kupiec. Filtered historical simulation is next on the list
- Realized vol is from close to close returns. Intraday data would give a cleaner target
- FOMC and earnings days aren't modelled
- Single asset models only, XOM would need an oil factor

---

## Files

- `Statistical_Vol.ipynb` - full analysis
- `volmodels.py` - models, rolling backtest, loss functions and stat tests
- `test_statistical.py` - 19 tests incl. look-ahead checks for GARCH and HAR
- `Project_3.ipynb`, `test.py`, `test_project_3.py`, `volatility_model.joblib` - old XGBoost version

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook Statistical_Vol.ipynb
pytest test_statistical.py -v
```

---

## Stack

Python, Pandas, NumPy, arch, statsmodels, SciPy, Matplotlib, yfinance

Papers used: Bollerslev 1986, Glosten-Jagannathan-Runkle 1993, Hansen 1994, Corsi 2009, Patton 2011, Diebold-Mariano 1995, Kupiec 1995, Christoffersen 1998
