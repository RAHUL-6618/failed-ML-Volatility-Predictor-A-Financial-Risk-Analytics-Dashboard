# Statistical Volatility Predictor
### GARCH, GJR-GARCH and HAR-RV forecasts of 21 day volatility, backtested out of sample

Forecasts how volatile a stock or index will be over the next month, and turns that into a 1 day VaR.
Built on the classic econometric models instead of ML.

---

## Why v2

v1 of this repo used XGBoost. It hit R² 0.95, but that number was mostly yesterday's vol predicting today's vol
(`Lag_Volatility_1` was ~96% of feature importance) and the target was the trailing 21 day window, which overlaps the feature by 20 days.
Against a naive "tomorrow = today" forecast it **lost on MSE for every ticker**.

So v2 fixes both problems:
- target is realized vol over the **next** 21 trading days (t+1 ... t+21), a real forecast
- models are the ones built for vol clustering: EWMA, GARCH(1,1), GJR-GARCH, HAR-RV
- every model is scored against the naive forecast with a proper significance test

v1 writeup is kept in [`docs/ML_v1_README.md`](docs/ML_v1_README.md).

---

## Data

Daily prices from Yahoo Finance, 2010 to Dec 2026. SPY, AAPL, MSFT, JPM, XOM, plus VIX as a benchmark.
Out of sample test period: Jan 2018 onwards (~2,200 days), covers COVID, the 2022 rate hikes and the 2025 selloff.

SPY daily returns: excess kurtosis 12.2, skew -0.55. Ljung-Box on squared returns p ≈ 0 → vol clusters, which is the whole reason GARCH exists.

---

## Models

| Model | What it does |
|---|---|
| Naive | next 21d vol = last 21d vol |
| EWMA | RiskMetrics, λ = 0.94 |
| GARCH(1,1) | Student-t errors |
| GJR-GARCH(1,1,1) | adds a leverage term for down days, skewed-t errors |
| HAR-RV | Corsi (2009), OLS on daily / weekly / monthly realized variance |
| VIX | the options market's own 30 day forecast, benchmark only |

GARCH and HAR are re-estimated every 21 days on an expanding window. In between, params are frozen but the forecast still updates with each new return. No model ever sees data after the day it forecasts from (tested, see `test_statistical.py`).

Full sample GJR fit on SPY:
- gamma = 0.28, alpha ≈ 0 → basically all the vol response comes from **down** days
- persistence 0.974, half-life of a vol shock ≈ 26 trading days

---

## Results, SPY out of sample

| Model | QLIKE ↓ | DM vs Naive | p-value | MZ beta | Bias |
|---|---|---|---|---|---|
| Naive | 0.734 | – | – | 0.46 | -0.002 |
| EWMA | 0.684 | -1.07 | 0.29 | 0.50 | +0.003 |
| GARCH(1,1) | 0.433 | -3.45 | 0.001 | 0.60 | +0.019 |
| **GJR-GARCH** | **0.422** | -3.20 | 0.001 | 0.57 | +0.026 |
| HAR-RV | 0.470 | -3.03 | 0.003 | **0.88** | +0.006 |
| VIX | 0.434 | -2.92 | 0.004 | 0.79 | +0.035 |

- **QLIKE** is the main loss, robust to noise in realized vol (Patton 2011)
- **DM** is Diebold-Mariano with Newey-West errors, needed because 21 day targets overlap. Negative = better than naive
- **MZ beta** from regressing actual on forecast, 1 is perfect

What it says:
- GJR-GARCH cuts QLIKE by **42%** vs naive, significant at 1%
- GJR is level with VIX (DM p = 0.61). A model using only past SPY returns matches the options market
- HAR is the only model whose forecasts are unbiased (Mincer-Zarnowitz joint test p = 0.59) and it has the lowest MSE
- VIX overpredicts realized vol by ~3.5 vol points on average, that's the variance risk premium
- EWMA isn't significantly better than naive

![SPY forecast vs actual](imgs/spy_forecast_vs_actual.png)

---

## Single stocks

v1 trained on SPY and used those weights on other tickers, which is why it underpredicted high vol names.
Here each ticker gets its own fit.

| Ticker | Naive | EWMA | GJR | HAR | GJR vs Naive p |
|---|---|---|---|---|---|
| SPY | 0.734 | 0.684 | **0.422** | 0.470 | 0.001 |
| AAPL | 0.383 | 0.337 | **0.251** | 0.292 | <0.001 |
| MSFT | 0.426 | 0.375 | **0.293** | 0.354 | <0.001 |
| JPM | 0.513 | 0.495 | **0.333** | 0.378 | 0.006 |
| XOM | 0.266 | 0.261 | **0.240** | 0.265 | 0.18 |

GJR wins on all 5, significant on 4. XOM is the exception, energy vol is driven more by oil shocks than by its own past returns.

---

## VaR backtest, SPY 1 day

| Model | Level | Expected | Breaches | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|
| GJR, Student-t | 99% | 22 | 39 | 0.002 ❌ | 0.71 ✅ |
| **GJR, skewed-t** | 99% | 22 | 32 | **0.058 ✅** | **0.48 ✅** |
| Historical sim (250d) | 99% | 22 | 42 | <0.001 ❌ | 0.001 ❌ |
| GJR, Student-t | 95% | 112 | 160 | <0.001 ❌ | 0.65 ✅ |
| GJR, skewed-t | 95% | 112 | 136 | 0.027 ❌ | 0.64 ✅ |
| Historical sim (250d) | 95% | 112 | 128 | 0.14 ✅ | <0.001 ❌ |

- Plain Student-t under-covers. The standardized residuals had skew of -0.95, symmetric t can't capture that. Switching to Hansen's skewed-t fixed the 99% level
- Historical sim gets the count about right at 95% but its breaches **cluster** (Christoffersen rejects), it's slow to react when vol jumps
- GARCH breaches are independent at both levels
- 95% skewed-t still has slightly too many breaches, see limitations

![VaR 2020](imgs/var_2020.png)

---

## Limitations

- GJR overshoots after big down days (99% VaR hit -25% in March 2020, worst actual day was -12%). It's also biased high on average
- 95% VaR still fails Kupiec with skewed-t. Filtered historical simulation would be the next thing to try
- Realized vol is from daily close to close returns. Intraday data (5 min RV) would give a much cleaner target
- No macro / event info, FOMC and earnings days aren't modelled
- XOM shows the limit of univariate models, a sector or oil factor would help

---

## Files

- `Statistical_Vol.ipynb` — full analysis, run top to bottom
- `volmodels.py` — models, rolling backtest, loss functions, DM / MZ / Kupiec / Christoffersen tests
- `test_statistical.py` — 19 tests, including no look-ahead checks for GARCH and HAR
- `Project_3.ipynb`, `test.py`, `test_project_3.py`, `volatility_model.joblib` — v1 (XGBoost)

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

## References

- Bollerslev (1986), GARCH
- Glosten, Jagannathan & Runkle (1993), GJR-GARCH
- Hansen (1994), skewed-t
- Corsi (2009), HAR-RV
- Patton (2011), QLIKE
- Diebold & Mariano (1995)
- Kupiec (1995), Christoffersen (1998)
