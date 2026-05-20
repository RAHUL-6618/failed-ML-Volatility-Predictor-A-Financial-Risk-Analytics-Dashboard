# ML Volatility Predictor: A Financial Risk Analytics Dashboard


[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-orange?style=flat-square)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square)](https://streamlit.io)
[![R²](https://img.shields.io/badge/Backtest%20R²-0.9492-brightgreen?style=flat-square)](#backtesting)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)

---
**Web App:** [ML Volatility Predictor Dashboard](https://ml-volatility-predictor-a-financial-risk-analytics-dashboard-w.streamlit.app/)
## Overview

Predicts the **annualized 21-day realized volatility** of publicly traded equities using an XGBoost regression model trained on engineered financial features. The model is served through a Streamlit dashboard with live data from Yahoo Finance.

The core research question driving this project: **can a machine learning model trained on a single liquid index replicate the volatility dynamics of individual equities it has never seen?**

The answer, based on the results here, is yes — with important caveats documented in the generalization section below.

---

## Methodology

### 1. Target Variable — Annualized Historical Volatility

The model learns to predict the 21-day rolling annualized volatility:

```math
\sigma_t = \sqrt{\frac{1}{n-1} \sum_{i=t-n}^{t} (r_i - \bar{r})^2} \times \sqrt{252}
```

Where:
```math
n = 21 \text{ (trading days)}, \quad \bar{r} = \text{mean log return over the window}, \quad 252 \approx \text{trading days per year}
```

### 2. Log Returns

```math
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
```

Log returns are used over simple returns because they are time-additive and better approximate a normal distribution over short horizons.

### 3. Relative Strength Index (RSI)

Momentum oscillator measuring the speed and magnitude of recent price changes:

```math
RSI = 100 - \frac{100}{1 + RS}, \qquad RS = \frac{\text{Avg Gain}_{14}}{\text{Avg Loss}_{14}}
```

RSI is included as a feature because momentum regimes (trending vs. mean-reverting) have historically correlated with volatility levels.

### 4. Momentum Features

```math
\text{Momentum}_{50} = \frac{P_t}{\text{SMA}_{50}} - 1, \qquad \text{Momentum}_{200} = \frac{P_t}{\text{SMA}_{200}} - 1
```

These capture whether the price is extended relative to its medium and long-term trend — a useful proxy for regime stress.

### 5. Model Evaluation — R²

```math
R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}
```

Where $y_i$ is realized volatility, $\hat{y}_i$ is the model's prediction, and $\bar{y}$ is the mean realized volatility over the test period.

---

## Feature Engineering

| Feature | Formula | Intuition |
|---|---|---|
| `Log_Returns` | $\ln(P_t / P_{t-1})$ | Daily return, log-scaled |
| `Volatility_21d` | Rolling std × √252 | Target variable |
| `SMA_50` | 50-day rolling mean of Close | Medium-term trend level |
| `SMA_200` | 200-day rolling mean of Close | Long-term trend level |
| `Momentum_50` | $(P_t / SMA_{50}) - 1$ | Price deviation from 50d trend |
| `Momentum_200` | $(P_t / SMA_{200}) - 1$ | Price deviation from 200d trend |
| `RSI_14` | 14-period RSI | Momentum regime |
| `Lag_Volatility_1` | $\sigma_{t-1}$ | Prior day volatility |
| `Lag_Volatility_5` | $\sigma_{t-5}$ | 5-day lag volatility |

Minimum 300 trading days of history required — SMA_200 consumes the first 200 rows and lag features consume an additional buffer on top.

---

## Model

**XGBoost Regressor** trained on SPY (S&P 500 ETF) data from 2018 onward.

Hyperparameters selected via GridSearchCV with 3-fold time-series cross-validation:

```python
XGBRegressor(
    n_estimators  = 200,
    learning_rate = 0.05,
    max_depth     = 3,
    subsample     = 0.8,
    random_state  = 42
)
```

`max_depth=3` was intentional — shallow trees reduce overfitting on financial time series where regimes shift and deep trees tend to memorize market-specific patterns that do not generalize.

---

## Performance

```
┌─────────────────────────────────────────────────────────────┐
│  METRIC                     VALUE       NOTE                │
├─────────────────────────────────────────────────────────────┤
│  Backtest Avg R² (5 fold)   0.9492      Walk-forward        │
│  Test Set R²                0.9471      Hold-out 20%        │
│  Real-world error (NVDA)    5.06%       Out-of-sample       │
│  Confidence interval        ± 4%        SPY-calibrated      │
└─────────────────────────────────────────────────────────────┘
```

### Backtesting

A single train/test split is insufficient for time series — it only tells you how the model performs on one slice of history. Walk-forward backtesting simulates real deployment by training on progressively longer windows and testing on what comes next.

For each split $k \in \{1, \ldots, K\}$:

**Train window:**
```math
D^{train}_k = \{(x_t, y_t) \mid t \in [T_0,\ T_k]\}
```

**Test window:**
```math
D^{test}_k = \{(x_t, y_t) \mid t \in [T_k,\ T'_k]\}
```

Results across 5 splits:

```
Split 1    R² = 0.9373
Split 2    R² = 0.9176
Split 3    R² = 0.9693
Split 4    R² = 0.9642
Split 5    R² = 0.9578
─────────────────────
Average    R² = 0.9492
```

The consistency across splits (all above 0.91) matters more than the average — it means the model is not a one-period fluke.

---

## Feature Importance

```
┌──────────────────────────────────────────────────────────┐
│  Lag_Volatility_1    ████████████████████████  ~96%      │
│  Lag_Volatility_5    █                          ~2%      │
│  RSI_14              ░                          ~1%      │
│  Momentum_50         ░                         <1%      │
│  Momentum_200        ░                         <1%      │
│  SMA_50              ░                         <1%      │
│  SMA_200             ░                         <1%      │
└──────────────────────────────────────────────────────────┘
```

`Lag_Volatility_1` accounting for ~96% of the decision is not a flaw — it is consistent with every major volatility model in academic literature. GARCH (Engle, 1982), EGARCH (Nelson, 1991), and EWMA all formalize the same empirical observation: **volatility is strongly autocorrelated**. High volatility today is the single best predictor of high volatility tomorrow.

---

## Generalization

The model was trained exclusively on **SPY** — a liquid, low-fee S&P 500 index ETF. It was never shown AAPL, TSLA, NVDA, or VTI during training. Deploying it on those tickers is a cross-asset generalization test.

**Why it generalizes:**

The dominant feature is `Lag_Volatility_1`. Volatility autocorrelation is not a property of SPY specifically — it is a structural property of financial time series that holds across asset classes, geographies, and market caps. This is documented extensively in literature and is the foundational assumption behind the entire GARCH model family.

By learning from a clean, liquid instrument (SPY), the model avoids overfitting to noise in individual stocks while still capturing the universal persistence of volatility.

**What this means in practice:**

When applied to TSLA or NVDA, the model is essentially asking: *given how volatile this stock was yesterday, how volatile should it be tomorrow?* That question has the same structure regardless of the ticker.

**Where it breaks down:**

Single-stock predictions carry more uncertainty than the ±4% confidence interval suggests — that interval was calibrated on SPY. Idiosyncratic shocks (earnings surprises, product recalls, executive departures) can break the autocorrelation assumption in individual equities in a way they rarely do for a diversified index. The model has no mechanism to anticipate those events.

This is a known limitation of any model built on realized volatility features without incorporating options market data (implied volatility). A natural extension would be adding VIX or ticker-specific IV as an additional feature.

---

## Risk Classification

```
Predicted Vol     Regime
─────────────     ──────────────────────────────────────────
< 0.15            LOW      — calm, trend-following environment
0.15 – 0.30       MODERATE — elevated risk, monitor closely
> 0.30            HIGH     — stress regime, tail risk elevated
```

Thresholds are based on SPY's long-run volatility distribution. SPY's 10-year average annualized volatility is approximately 15%, placing the LOW/MODERATE boundary near the historical mean.

---

## Project Structure

```
ML-Volatility-Predictor/
├── test_project_3.py        # Streamlit dashboard
├── test.py                  # pytest test suite (36 tests)
├── volatility_model.joblib  # trained XGBoost model
├── Project_3.ipynb          # training notebook
└── README.md
```

---

## Setup

```bash
git clone https://github.com/RAHUL-6618/ML-Volatility-Predictor-A-Financial-Risk-Analytics-Dashboard.git
cd ML-Volatility-Predictor-A-Financial-Risk-Analytics-Dashboard

pip install pandas yfinance joblib numpy scikit-learn xgboost streamlit matplotlib seaborn pytest
```

```bash
# dashboard
streamlit run test_project_3.py

# test suite
pytest test.py -v
```

---

## Limitations & Extensions

- Confidence interval (±4%) is calibrated on SPY — treat single-stock intervals as directional, not precise
- No options market data — implied volatility (VIX, ticker IV) would meaningfully improve single-stock accuracy
- Model is retrained manually — a production deployment would schedule weekly retraining on fresh data
- Regime shifts (2020 COVID crash, 2022 rate hike cycle) stress the autocorrelation assumption in ways the model partially captures through lag features but cannot fully anticipate

---
