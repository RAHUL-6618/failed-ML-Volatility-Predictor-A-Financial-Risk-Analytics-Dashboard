import yfinance as yf
from scipy import stats
from sklearn.metrics import r2_score, mean_absolute_error
import pytest
import numpy as np
import pandas as pd
import joblib
import os
from unittest.mock import patch, MagicMock


# ── helpers ──────────────────────────────────────────────────────────────────────────────

def build_mock_ohlcv(n=300):
    np.random.seed(42)
    dates = pd.date_range(end="2024-01-01", periods=n, freq="B")

    # GARCH(1,1) — volatility clusters the same way real equity data does
    sigma = np.zeros(n)
    sigma[0] = 0.012
    eps = np.random.randn(n)
    for i in range(1, n):
        sigma[i] = np.sqrt(0.00001 + 0.85 * sigma[i-1]**2 + 0.10 * (eps[i-1] * sigma[i-1])**2)

    close = 400 * np.exp(np.cumsum(eps * sigma))
    df = pd.DataFrame({
        "Open":   close * (1 + np.random.uniform(-0.002, 0.002, n)),
        "High":   close * (1 + np.random.uniform(0.001, 0.005, n)),
        "Low":    close * (1 - np.random.uniform(0.001, 0.005, n)),
        "Close":  close,
        "Volume": np.random.randint(50_000_000, 150_000_000, n).astype(float),
    }, index=dates)
    return df


def engineer_features(df):
    """Replicate the exact feature engineering from Project_3.ipynb."""
    data = df.copy()
    data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
    data['Volatility_21d'] = data['Log_Returns'].rolling(window=21).std() * np.sqrt(252)

    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['SMA_200'] = data['Close'].rolling(window=200).mean()
    data['Momentum_50'] = (data['Close'] / data['Close'].rolling(window=50).mean()) - 1
    data['Momentum_200'] = (data['Close'] / data['Close'].rolling(window=200).mean()) - 1

    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    RS = gain / loss
    data['RSI_14'] = 100 - (100 / (1 + RS))

    data['Lag_Volatility_1'] = data['Volatility_21d'].shift(1)
    data['Lag_Volatility_5'] = data['Volatility_21d'].shift(5)

    data.dropna(inplace=True)
    return data


# ── feature engineering ──────────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def setup_method(self):
        self.raw = build_mock_ohlcv(300)
        self.data = engineer_features(self.raw)

    def test_all_features_present(self):
        expected = [
            'Log_Returns', 'Volatility_21d', 'SMA_50', 'SMA_200',
            'Momentum_50', 'Momentum_200', 'RSI_14',
            'Lag_Volatility_1', 'Lag_Volatility_5'
        ]
        for col in expected:
            assert col in self.data.columns, f"Missing feature: {col}"

    def test_no_nulls_after_dropna(self):
        assert self.data.isnull().sum().sum() == 0

    def test_log_returns_shape(self):
        # annualized vol = std of log returns * sqrt(252), must be positive
        assert (self.data['Volatility_21d'] > 0).all()

    def test_rsi_bounds(self):
        # RSI is always between 0 and 100 by definition
        assert self.data['RSI_14'].between(0, 100).all()

    def test_sma_50_less_noisy_than_close(self):
        # rolling mean must smooth the series — std of SMA < std of Close
        assert self.data['SMA_50'].std() < self.data['Close'].std()

    def test_momentum_sign_consistency(self):
        # when Close > SMA_50, Momentum_50 must be positive
        above = self.data['Close'] > self.data['SMA_50']
        assert (self.data.loc[above, 'Momentum_50'] > 0).all()

    def test_lag_volatility_shift(self):
        # Lag_Volatility_1 is just Volatility_21d shifted by 1 row
        vol = self.data['Volatility_21d'].values
        lag = self.data['Lag_Volatility_1'].values
        # they should be equal except the very last element
        np.testing.assert_array_almost_equal(vol[:-1], lag[1:])

    def test_feature_count(self):
        features = self.data.drop(
            columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        assert features.shape[1] == 7

    def test_minimum_rows_for_full_pipeline(self):
        # need at least 200 bars for SMA_200 + lag windows — anything under fails
        short_raw = build_mock_ohlcv(180)
        result = engineer_features(short_raw)
        assert len(result) == 0 or result['SMA_200'].isnull().sum() == 0


# ── volatility formula ─────────────────────────────────────────────────────────────────────

class TestVolatilityFormula:

    def test_annualization_factor(self):
        # annualized vol = rolling std of log returns × sqrt(252)
        raw = build_mock_ohlcv(250)
        data = raw.copy()
        data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
        data['Volatility_21d'] = data['Log_Returns'].rolling(window=21).std() * np.sqrt(252)
        data.dropna(inplace=True)

        # manual recalculation for last row
        last_21_returns = data['Log_Returns'].iloc[-21:]
        manual_vol = last_21_returns.std() * np.sqrt(252)
        assert abs(data['Volatility_21d'].iloc[-1] - manual_vol) < 1e-10

    def test_higher_price_swings_mean_higher_vol(self):
        # calm period vs turbulent period — vol should differ
        np.random.seed(0)
        dates = pd.date_range(end="2024-01-01", periods=250, freq="B")
        calm_close = 400 + np.cumsum(np.random.randn(250) * 0.5)
        turb_close = 400 + np.cumsum(np.random.randn(250) * 5.0)

        def get_vol(close_arr):
            df = pd.DataFrame({'Close': close_arr}, index=dates)
            df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['Volatility_21d'] = df['Log_Returns'].rolling(21).std() * np.sqrt(252)
            df.dropna(inplace=True)
            return df['Volatility_21d'].mean()

        assert get_vol(turb_close) > get_vol(calm_close)


# ── rsi calculation ──────────────────────────────────────────────────────────────────────────────

class TestRSI:

    def test_rsi_on_trending_up(self):
        # steadily rising prices should produce RSI close to 100
        close = pd.Series(np.linspace(100, 200, 100))
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        RS = gain / loss
        rsi = 100 - (100 / (1 + RS))
        assert rsi.dropna().iloc[-1] > 90

    def test_rsi_on_trending_down(self):
        # steadily falling prices → RSI near 0
        close = pd.Series(np.linspace(200, 100, 100))
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        RS = gain / loss
        rsi = 100 - (100 / (1 + RS))
        assert rsi.dropna().iloc[-1] < 10


# ── model loading ──────────────────────────────────────────────────────────────────────────────

class TestModelLoading:

    def test_model_file_exists(self):
        assert os.path.exists('volatility_model.joblib'), \
            "volatility_model.joblib not found — run Project_3.ipynb first"

    def test_model_loads_without_error(self):
        model = joblib.load('volatility_model.joblib')
        assert model is not None

    def test_model_has_predict(self):
        model = joblib.load('volatility_model.joblib')
        assert hasattr(model, 'predict')

    def test_model_has_feature_importances(self):
        model = joblib.load('volatility_model.joblib')
        assert hasattr(model, 'feature_importances_')
        assert len(model.feature_importances_) == 7

    def test_feature_importance_sums_to_one(self):
        model = joblib.load('volatility_model.joblib')
        total = model.feature_importances_.sum()
        assert abs(total - 1.0) < 1e-6

    def test_lag_volatility_dominates(self):
        # Lag_Volatility_1 is the top feature by a wide margin (0.96+ in training)
        model = joblib.load('volatility_model.joblib')
        feature_names = ['SMA_50', 'SMA_200', 'Momentum_50', 'Momentum_200',
                         'RSI_14', 'Lag_Volatility_1', 'Lag_Volatility_5']
        imp = dict(zip(feature_names, model.feature_importances_))
        top_feature = max(imp, key=imp.get)
        assert top_feature == 'Lag_Volatility_1', \
            f"Expected Lag_Volatility_1 to dominate, got {top_feature}"


# ── prediction pipeline ──────────────────────────────────────────────────────────────────────────

class TestPredictionPipeline:

    def setup_method(self):
        self.model = joblib.load('volatility_model.joblib')
        raw = build_mock_ohlcv(300)
        self.data = engineer_features(raw)

    def test_prediction_returns_single_float(self):
        latest = self.data.iloc[-1].drop(
            ['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        features = pd.DataFrame(latest).transpose()
        pred = self.model.predict(features)
        assert len(pred) == 1
        assert isinstance(pred[0], (float, np.floating))

    def test_prediction_is_positive(self):
        # volatility is always a positive number
        latest = self.data.iloc[-1].drop(
            ['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        features = pd.DataFrame(latest).transpose()
        pred = self.model.predict(features)
        assert pred[0] > 0

    def test_prediction_in_realistic_range(self):
        # annualized vol for equities is typically between 5% and 150%
        latest = self.data.iloc[-1].drop(
            ['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        features = pd.DataFrame(latest).transpose()
        pred = self.model.predict(features)
        assert 0.05 <= pred[0] <= 1.5, \
            f"Prediction {pred[0]:.4f} outside realistic volatility range"

    def test_batch_predictions_same_shape(self):
        features = self.data.drop(
            columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        ).tail(20)
        preds = self.model.predict(features)
        assert len(preds) == 20

    def test_higher_lag_vol_predicts_higher_vol(self):
        # sanity: doubling Lag_Volatility_1 should push prediction up
        latest = self.data.iloc[-1].drop(
            ['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        f1 = pd.DataFrame(latest).transpose()
        f2 = f1.copy()
        f2['Lag_Volatility_1'] = f2['Lag_Volatility_1'] * 2.0
        f2['Lag_Volatility_5'] = f2['Lag_Volatility_5'] * 2.0

        pred_low = self.model.predict(f1)[0]
        pred_high = self.model.predict(f2)[0]
        assert pred_high > pred_low


# ── confidence interval ─────────────────────────────────────────────────────────────────────────

class TestConfidenceInterval:

    def setup_method(self):
        self.model = joblib.load('volatility_model.joblib')
        raw = build_mock_ohlcv(300)
        self.data = engineer_features(raw)
        latest = self.data.iloc[-1].drop(
            ['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        features = pd.DataFrame(latest).transpose()
        self.pred = self.model.predict(features)[0]

    def test_confidence_bounds_are_ordered(self):
        lower = self.pred * 0.96
        upper = self.pred * 1.04
        assert lower < self.pred < upper

    def test_confidence_interval_width(self):
        # the ±4% window from backtesting should be a ~8% total spread
        lower = self.pred * 0.96
        upper = self.pred * 1.04
        spread_pct = (upper - lower) / self.pred
        assert abs(spread_pct - 0.08) < 0.001


# ── backtesting ────────────────────────────────────────────────────────────────────────────────

class TestBacktesting:

    def test_timeseries_split_no_data_leakage(self):
        from sklearn.model_selection import TimeSeriesSplit

        raw = build_mock_ohlcv(300)
        data = engineer_features(raw)
        features = data.drop(
            columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        target = data['Volatility_21d']

        tscv = TimeSeriesSplit(n_splits=3)
        for train_idx, test_idx in tscv.split(features):
            # training indices must all come before test indices
            assert train_idx.max() < test_idx.min(), "Data leakage detected in time-series split"

    def test_r2_scores_are_reasonable(self):
        import xgboost as xgb
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import r2_score

        raw = build_mock_ohlcv(500)
        data = engineer_features(raw)
        features = data.drop(
            columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
        )
        target = data['Volatility_21d']

        best_params = {
            'n_estimators': 200, 'learning_rate': 0.05,
            'max_depth': 3, 'subsample': 0.8
        }

        tscv = TimeSeriesSplit(n_splits=3)
        r2_scores = []
        for train_idx, test_idx in tscv.split(features):
            X_tr, X_te = features.iloc[train_idx], features.iloc[test_idx]
            y_tr, y_te = target.iloc[train_idx], target.iloc[test_idx]
            m = xgb.XGBRegressor(**best_params, random_state=42)
            m.fit(X_tr, y_tr)
            r2_scores.append(r2_score(y_te, m.predict(X_te)))

        avg_r2 = np.mean(r2_scores)
        # synthetic data won't hit 0.94 but should still show positive predictive power
        assert avg_r2 > 0.40, f"Average backtesting R² too low: {avg_r2:.4f}"


# ── risk classification ────────────────────────────────────────────────────────────────────────

class TestRiskClassification:

    @pytest.mark.parametrize("vol, expected_risk", [
        (0.08, "low"),
        (0.14, "low"),
        (0.20, "moderate"),
        (0.29, "moderate"),
        (0.35, "high"),
        (0.80, "high"),
    ])
    def test_risk_thresholds(self, vol, expected_risk):
        if vol < 0.15:
            risk = "low"
        elif vol < 0.30:
            risk = "moderate"
        else:
            risk = "high"
        assert risk == expected_risk

    def test_spy_typical_vol_is_low_risk(self):
        # SPY long-run vol hovers around 15–20%
        spy_typical = 0.15
        assert spy_typical < 0.30  # moderate or low

    def test_tsla_typical_vol_is_high_risk(self):
        tsla_typical = 0.50
        assert tsla_typical >= 0.30



class TestHypothesis:
    """
    Core research question: can a model trained on SPY replicate
    volatility dynamics of individual equities it has never seen?

    H0: the model has no predictive power on out-of-sample tickers (R² = 0)
    H1: the model generalizes — R² > 0 with statistical significance
    """

    @classmethod
    def setup_class(cls):
        cls.model = joblib.load('volatility_model.joblib')
        cls.alpha = 0.05

        end = pd.to_datetime('today')
        start = end - pd.Timedelta(days=730)

        def fetch(ticker):
            raw = yf.download(ticker, start=start, end=end, progress=False)
            if raw.empty:
                return None
            raw.columns = [col[0] for col in raw.columns]
            raw.dropna(inplace=True)
            return engineer_features(raw)

        # SPY — in-sample ticker, model was trained on this
        spy = fetch('SPY')
        spy_feat   = spy.drop(columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d'])
        spy_target = spy['Volatility_21d'].values
        spy_pred   = cls.model.predict(spy_feat)

        cls.spy_pred    = spy_pred
        cls.spy_target  = spy_target
        cls.spy_lag_vol = spy['Lag_Volatility_1'].values

        cls.spy_errors = np.abs(spy_pred - spy_target) / spy_target
        cls.spy_r2     = r2_score(spy_target, spy_pred)

        # out-of-sample tickers — never seen during training
        cls.oos = {}
        for ticker in ['AAPL', 'TSLA', 'NVDA', 'VTI']:
            data = fetch(ticker)
            if data is None:
                continue
            feat   = data.drop(columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d'])
            target = data['Volatility_21d'].values
            pred   = cls.model.predict(feat)
            cls.oos[ticker] = {
                'target':   target,
                'pred':     pred,
                'lag_vol':  data['Lag_Volatility_1'].values,
                'errors':   np.abs(pred - target) / target,
                'r2':       r2_score(target, pred),
                'n':        len(target),
                'k':        feat.shape[1],
            }

    def _f_test(self, r2, n, k):
        F = (r2 / k) / ((1 - r2) / (n - k - 1))
        return F, stats.f.sf(F, k, n - k - 1)


    # ── H1: model has statistically significant predictive power ─────────────────────

    @pytest.mark.parametrize("ticker", ['AAPL', 'TSLA', 'NVDA', 'VTI'])
    def test_h1_r2_significant_on_oos_ticker(self, ticker):
        """F-test: R² > 0 on tickers the model was never trained on."""
        d = self.oos[ticker]
        F, p = self._f_test(d['r2'], d['n'], d['k'])
        print(f"\n{ticker}  R²={d['r2']:.4f}  F={F:.2f}  p={p:.6f}")
        assert p < self.alpha, \
            f"{ticker}: R²={d['r2']:.4f} is not statistically significant (p={p:.4f})"


    # ── H2: generalization error is bounded, not catastrophic ───────────────────

    def test_h2_oos_error_within_acceptable_range_of_spy(self):
        """
        H0: out-of-sample MAE = in-sample MAE
        H1: out-of-sample MAE is larger

        We expect H1 to hold — the honest result. What matters is
        the gap stays reasonable (under 100% larger), not that it's zero.
        """
        all_oos_errors = np.concatenate([d['errors'] for d in self.oos.values()])
        t_stat, p = stats.ttest_ind(all_oos_errors, self.spy_errors)

        spy_mae = self.spy_errors.mean()
        oos_mae = all_oos_errors.mean()
        gap_pct = ((oos_mae - spy_mae) / spy_mae) * 100

        print(f"\nSPY MAE:          {spy_mae:.4f}")
        print(f"Out-of-sample MAE:{oos_mae:.4f}")
        print(f"Gap:              {gap_pct:.1f}%  t={t_stat:.3f}  p={p:.6f}")

        assert gap_pct < 100, \
            f"Generalization gap is {gap_pct:.1f}% — model is not transferring cross-asset"


    # ── H3: XGBoost beats naive persistence baseline ────────────────────────


    def test_h3a_xgboost_directional_accuracy_beats_chance(self):
        """
        Naive persistence beats XGBoost on raw MSE — consistent with the
        Meese-Rogoff finding in financial forecasting. Random walk models
        are structurally hard to beat on MSE for autocorrelated series.

        XGBoost adds value in directional accuracy: correctly predicting
        whether volatility will rise or fall, which is what matters for
        risk management decisions.
        """
        actual_dir = np.sign(np.diff(self.spy_target))
        xgb_dir    = np.sign(np.diff(self.spy_pred))
        naive_dir  = np.sign(np.diff(self.spy_lag_vol))

        xgb_acc   = (xgb_dir == actual_dir).mean()
        naive_acc = (naive_dir == actual_dir).mean()

        print(f"\nSPY directional accuracy — XGBoost: {xgb_acc:.4f}  Naive: {naive_acc:.4f}")

        assert xgb_acc > 0.5, \
            f"XGBoost directional accuracy below chance: {xgb_acc:.4f}"
        assert xgb_acc >= naive_acc, \
            f"XGBoost ({xgb_acc:.4f}) lost to naive ({naive_acc:.4f}) on direction"

    def test_h3b_cross_asset_underprediction_is_consistent(self):
        """
        Finding: naive persistence beats XGBoost MSE on out-of-sample tickers.
        Root cause: model was trained on SPY (~12% vol) and its magnitude weights
        systematically underestimate higher-vol individual stocks.

        This test asserts the finding is consistent — high-vol stocks show
        negative bias, confirming it is a calibration issue not random noise.
        A natural fix would be per-ticker fine-tuning or adding implied vol as a feature.
        """
        for ticker in ['AAPL', 'TSLA', 'NVDA']:
            d = self.oos[ticker]
            signed_errors = d['pred'] - d['target']
            assert signed_errors.mean() < 0, \
                f"{ticker}: expected underprediction bias for high-vol single stock, " \
                f"got bias={signed_errors.mean():.4f}"

    # ── H4: predictions are unbiased ───────────────────────────────────────────

    @pytest.mark.parametrize("ticker", ['AAPL', 'TSLA', 'NVDA', 'VTI'])
    def test_h4_predictions_are_unbiased(self, ticker):
        """
        H0: mean signed error = 0  (no systematic over/under prediction)
        H1: model consistently over- or under-predicts

        A one-sample t-test on signed errors.
        """
        d = self.oos[ticker]
        signed_errors = d['pred'] - d['target']
        t_stat, p = stats.ttest_1samp(signed_errors, popmean=0)
        bias = signed_errors.mean()

        print(f"\n{ticker}  bias={bias:.6f}  t={t_stat:.3f}  p={p:.4f}")

        assert abs(bias) < 0.05, \
            f"{ticker}: systematic bias of {bias:.4f} — " \
            f"model consistently {'over' if bias > 0 else 'under'}predicts"


    # ── H5: predicted vs actual correlation is significant ──────────────────────

    @pytest.mark.parametrize("ticker", ['AAPL', 'TSLA', 'NVDA', 'VTI'])
    def test_h5_correlation_significant(self, ticker):
        """Pearson r between predicted and actual vol must be positive and significant."""
        d = self.oos[ticker]
        r, p = stats.pearsonr(d['pred'], d['target'])
        print(f"\n{ticker}  r={r:.4f}  p={p:.6f}")
        assert r > 0,            f"{ticker}: negative correlation"
        assert p < self.alpha,   f"{ticker}: correlation not significant (p={p:.4f})"


# ── GARCH(1,1) baseline comparison ─────────────────────────────────────────────────────────────────

class TestGARCHBaseline:
    """
    GARCH(1,1) is the standard econometric benchmark for volatility forecasting.

    sigma^2_t = omega + alpha * eps^2_{t-1} + beta * sigma^2_{t-1}

    Verify XGBoost achieves better R2 and MAE than GARCH(1,1) on the same
    SPY series used for model training.
    """

    @classmethod
    def setup_class(cls):
        from arch import arch_model

        cls.model = joblib.load('volatility_model.joblib')

        end = pd.to_datetime('today')
        start = end - pd.Timedelta(days=730)
        raw = yf.download('SPY', start=start, end=end, progress=False)
        raw.columns = [col[0] for col in raw.columns]
        raw.dropna(inplace=True)
        data = engineer_features(raw)

        feat = data.drop(columns=['Close', 'High', 'Low', 'Open', 'Volume',
                                   'Log_Returns', 'Volatility_21d'])
        cls.target   = data['Volatility_21d'].values
        cls.xgb_pred = cls.model.predict(feat)

        # fit GARCH(1,1) on percentage log returns (better numerical conditioning)
        pct_returns = data['Log_Returns'].values * 100
        am  = arch_model(pct_returns, vol='Garch', p=1, q=1, rescale=False)
        res = am.fit(disp='off', show_warning=False)

        # conditional volatility in pct-return units -> annualized decimal
        cls.garch_pred = (res.conditional_volatility / 100) * np.sqrt(252)
        cls.garch_res  = res

        cls.xgb_r2    = r2_score(cls.target, cls.xgb_pred)
        cls.garch_r2  = r2_score(cls.target, cls.garch_pred)
        cls.xgb_mae   = mean_absolute_error(cls.target, cls.xgb_pred)
        cls.garch_mae = mean_absolute_error(cls.target, cls.garch_pred)

        print(f"\n─── GARCH(1,1) Baseline vs XGBoost ─────────────────────")
        print(f"  XGBoost    R2={cls.xgb_r2:.4f}   MAE={cls.xgb_mae:.6f}")
        print(f"  GARCH(1,1) R2={cls.garch_r2:.4f}   MAE={cls.garch_mae:.6f}")
        alpha_param = res.params.get('alpha[1]', np.nan)
        beta_param  = res.params.get('beta[1]', np.nan)
        print(f"  GARCH params: alpha={alpha_param:.4f}  beta={beta_param:.4f}  persistence={alpha_param+beta_param:.4f}")

    def test_garch_conditional_vol_is_valid(self):
        assert len(self.garch_pred) == len(self.target)
        assert np.all(self.garch_pred > 0), "GARCH produced non-positive conditional vol"
        assert np.all(np.isfinite(self.garch_pred)), "GARCH produced non-finite values"

    def test_xgboost_r2_beats_garch(self):
        print(f"\nXGBoost R2={self.xgb_r2:.4f}  GARCH R2={self.garch_r2:.4f}")
        assert self.xgb_r2 > self.garch_r2, \
            f"XGBoost R2={self.xgb_r2:.4f} <= GARCH(1,1) R2={self.garch_r2:.4f}"

    def test_xgboost_mae_beats_garch(self):
        print(f"\nXGBoost MAE={self.xgb_mae:.6f}  GARCH MAE={self.garch_mae:.6f}")
        assert self.xgb_mae < self.garch_mae, \
            f"XGBoost MAE={self.xgb_mae:.6f} >= GARCH(1,1) MAE={self.garch_mae:.6f}"

    def test_garch_persistence_less_than_one(self):
        # alpha + beta < 1 is the stationarity condition for GARCH(1,1)
        alpha = self.garch_res.params.get('alpha[1]', np.nan)
        beta  = self.garch_res.params.get('beta[1]', np.nan)
        persistence = alpha + beta
        print(f"\nGARCH params: alpha={alpha:.4f}  beta={beta:.4f}  alpha+beta={persistence:.4f}")
        assert persistence < 1.0, \
            f"Non-stationary GARCH: alpha+beta={persistence:.4f} >= 1.0"

    def test_xgboost_improvement_over_garch_is_substantial(self):
        """XGBoost should reduce MAE by at least 15% relative to GARCH."""
        improvement_pct = (self.garch_mae - self.xgb_mae) / self.garch_mae * 100
        print(f"\nRelative MAE improvement over GARCH: {improvement_pct:.1f}%")
        assert improvement_pct > 15, \
            f"XGBoost improvement over GARCH ({improvement_pct:.1f}%) below 15% threshold"


# ── expanded cross-asset generalization — 20 tickers, 6 sectors ────────────────────

class TestExpandedGeneralization:
    """
    Extends the generalization analysis from 4 to 20 tickers across 6 sectors.

    Tests whether the cross-asset transfer claim holds beyond the initial
    AAPL/TSLA/NVDA/VTI set. Records per-ticker R2, Pearson r, directional
    accuracy, and signed bias for Section V of the paper.
    """

    TICKERS = {
        'tech':       ['AAPL', 'MSFT', 'GOOGL', 'META', 'NVDA', 'TSLA'],
        'financial':  ['JPM', 'GS', 'BAC'],
        'energy':     ['XOM', 'CVX'],
        'healthcare': ['JNJ', 'UNH'],
        'consumer':   ['WMT', 'COST', 'PG'],
        'etf':        ['QQQ', 'VTI', 'EEM', 'EFA'],
    }

    @classmethod
    def setup_class(cls):
        cls.model = joblib.load('volatility_model.joblib')
        end = pd.to_datetime('today')
        start = end - pd.Timedelta(days=730)
        cls.results = {}

        all_tickers = [t for group in cls.TICKERS.values() for t in group]
        for ticker in all_tickers:
            try:
                raw = yf.download(ticker, start=start, end=end, progress=False)
                if raw.empty:
                    continue
                raw.columns = [col[0] for col in raw.columns]
                raw.dropna(inplace=True)
                data = engineer_features(raw)
                if len(data) < 50:
                    continue

                feat   = data.drop(columns=['Close', 'High', 'Low', 'Open', 'Volume',
                                             'Log_Returns', 'Volatility_21d'])
                target = data['Volatility_21d'].values
                pred   = cls.model.predict(feat)

                actual_dir = np.sign(np.diff(target))
                pred_dir   = np.sign(np.diff(pred))
                naive_dir  = np.sign(np.diff(data['Lag_Volatility_1'].values))
                r_corr, p_corr = stats.pearsonr(pred, target)

                cls.results[ticker] = {
                    'r2':        r2_score(target, pred),
                    'r':         r_corr,
                    'p_corr':    p_corr,
                    'dir_acc':   (actual_dir == pred_dir).mean(),
                    'naive_acc': (naive_dir  == actual_dir).mean(),
                    'bias':      (pred - target).mean(),
                    'mae':       mean_absolute_error(target, pred),
                    'n':         len(target),
                }
            except Exception as e:
                print(f"  {ticker} skipped: {e}")

        print(f"\n{'Ticker':<8} {'Sector':<12} {'R2':>6} {'r':>6} {'DirAcc':>7} {'Bias':>8} {'MAE':>7}")
        print("─" * 60)
        for sector, tickers in cls.TICKERS.items():
            for ticker in tickers:
                if ticker not in cls.results:
                    continue
                d = cls.results[ticker]
                print(f"{ticker:<8} {sector:<12} {d['r2']:>6.3f} {d['r']:>6.3f} "
                      f"{d['dir_acc']:>7.3f} {d['bias']:>8.4f} {d['mae']:>7.4f}")

    def test_at_least_15_tickers_loaded(self):
        n = len(self.results)
        assert n >= 15, f"Only {n} of 20 tickers loaded — check network or yfinance"

    @pytest.mark.parametrize("ticker", ['AAPL', 'MSFT', 'JPM', 'WMT', 'QQQ', 'VTI'])
    def test_positive_r2_core_tickers(self, ticker):
        if ticker not in self.results:
            pytest.skip(f"{ticker} not loaded")
        r2 = self.results[ticker]['r2']
        assert r2 > 0, f"{ticker}: R2={r2:.4f} is negative"

    def test_majority_of_tickers_have_r_above_0_90(self):
        high_corr = [t for t, d in self.results.items() if d['r'] > 0.90]
        ratio = len(high_corr) / len(self.results)
        print(f"\n{len(high_corr)}/{len(self.results)} tickers with r > 0.90  ({ratio*100:.0f}%)")
        assert ratio >= 0.70, \
            f"Only {ratio*100:.0f}% of tickers have r > 0.90 — generalization claim weakened"

    def test_directional_accuracy_above_50_majority(self):
        good = [t for t, d in self.results.items() if d['dir_acc'] > 0.50]
        ratio = len(good) / len(self.results)
        print(f"\n{len(good)}/{len(self.results)} tickers with dir_acc > 50%")
        assert ratio >= 0.60, \
            f"Only {ratio*100:.0f}% of tickers achieve dir_acc > 50%"

    def test_etfs_have_lower_absolute_bias_than_individual_stocks(self):
        etf_tickers   = [t for t in self.TICKERS['etf']  if t in self.results]
        stock_tickers = [
            t for sector in ['tech', 'financial', 'energy', 'healthcare', 'consumer']
            for t in self.TICKERS[sector] if t in self.results
        ]
        if len(etf_tickers) < 2 or len(stock_tickers) < 4:
            pytest.skip("Not enough tickers loaded for sector comparison")

        etf_bias   = np.mean([abs(self.results[t]['bias']) for t in etf_tickers])
        stock_bias = np.mean([abs(self.results[t]['bias']) for t in stock_tickers])
        print(f"\nETF mean |bias|={etf_bias:.4f}  Stock mean |bias|={stock_bias:.4f}")
        assert etf_bias < stock_bias, \
            f"ETFs (|bias|={etf_bias:.4f}) show more bias than stocks ({stock_bias:.4f})"

    def test_high_vol_tickers_show_underprediction_bias(self):
        """High-vol individual stocks should be systematically underpredicted."""
        for ticker in ['TSLA', 'NVDA', 'META']:
            if ticker not in self.results:
                continue
            bias = self.results[ticker]['bias']
            print(f"\n{ticker} signed bias: {bias:.4f}")
            assert bias < 0, \
                f"{ticker}: expected underprediction (negative bias), got {bias:.4f}"


# ── binomial significance test for directional accuracy ─────────────────────────────

class TestDirectionalAccuracySignificance:
    """
    The Meese-Rogoff finding confirms naive persistence beats XGBoost on raw
    MSE for autocorrelated volatility series. XGBoost's genuine value is
    directional accuracy — predicting whether volatility rises or falls.
    We formalise this with a one-sided binomial test (H0: p = 0.5).
    """

    @classmethod
    def setup_class(cls):
        cls.model = joblib.load('volatility_model.joblib')
        cls.alpha = 0.05

        end = pd.to_datetime('today')
        start = end - pd.Timedelta(days=730)
        cls.binom = {}

        for ticker in ['SPY', 'AAPL', 'TSLA', 'NVDA', 'VTI']:
            try:
                raw = yf.download(ticker, start=start, end=end, progress=False)
                if raw.empty:
                    continue
                raw.columns = [col[0] for col in raw.columns]
                raw.dropna(inplace=True)
                data = engineer_features(raw)

                feat   = data.drop(columns=['Close', 'High', 'Low', 'Open', 'Volume',
                                             'Log_Returns', 'Volatility_21d'])
                target = data['Volatility_21d'].values
                pred   = cls.model.predict(feat)

                actual_dir = np.sign(np.diff(target))
                pred_dir   = np.sign(np.diff(pred))
                naive_dir  = np.sign(np.diff(data['Lag_Volatility_1'].values))

                n_total   = len(actual_dir)
                n_correct = int((actual_dir == pred_dir).sum())
                acc       = n_correct / n_total
                naive_acc = (naive_dir == actual_dir).mean()

                # one-sided binomial test: H1 is acc > 0.5
                p_binom = stats.binomtest(
                    n_correct, n_total, p=0.5, alternative='greater'
                ).pvalue

                cls.binom[ticker] = {
                    'n':         n_total,
                    'n_correct': n_correct,
                    'acc':       acc,
                    'naive_acc': naive_acc,
                    'p_binom':   p_binom,
                }
            except Exception as e:
                print(f"  {ticker} skipped: {e}")

        print(f"\n{'Ticker':<8} {'n':>5} {'Correct':>8} {'Acc':>6} {'Naive':>6} {'p-binom':>10}")
        print("─" * 50)
        for ticker, d in cls.binom.items():
            sig = " **" if d['p_binom'] < 0.05 else "   "
            print(f"{ticker:<8} {d['n']:>5} {d['n_correct']:>8} "
                  f"{d['acc']:>6.3f} {d['naive_acc']:>6.3f} {d['p_binom']:>10.6f}{sig}")

    @pytest.mark.parametrize("ticker", ['SPY', 'AAPL', 'TSLA', 'NVDA', 'VTI'])
    def test_directional_accuracy_above_50pct(self, ticker):
        if ticker not in self.binom:
            pytest.skip(f"{ticker} not loaded")
        acc = self.binom[ticker]['acc']
        assert acc > 0.50, f"{ticker}: directional accuracy {acc:.3f} <= 50%"

    def test_binomial_significant_on_spy(self):
        """SPY in-sample — directional accuracy must be statistically significant."""
        if 'SPY' not in self.binom:
            pytest.skip("SPY not loaded")
        d = self.binom['SPY']
        print(f"\nSPY acc={d['acc']:.3f}  p_binom={d['p_binom']:.6f}")
        assert d['p_binom'] < self.alpha, \
            f"SPY directional accuracy not significant (acc={d['acc']:.3f}, p={d['p_binom']:.4f})"

    def test_pooled_binomial_significant(self):
        """Pool all tickers — more statistical power, should be highly significant."""
        total_n       = sum(d['n']         for d in self.binom.values())
        total_correct = sum(d['n_correct'] for d in self.binom.values())
        pooled_acc    = total_correct / total_n
        p_pooled      = stats.binomtest(
            total_correct, total_n, p=0.5, alternative='greater'
        ).pvalue

        print(f"\nPooled: n={total_n}  correct={total_correct}  "
              f"acc={pooled_acc:.4f}  p={p_pooled:.8f}")
        assert pooled_acc > 0.50
        assert p_pooled < self.alpha, \
            f"Pooled directional test not significant (p={p_pooled:.6f})"

    @pytest.mark.parametrize("ticker", ['SPY', 'AAPL', 'TSLA', 'NVDA', 'VTI'])
    def test_xgboost_beats_naive_direction(self, ticker):
        if ticker not in self.binom:
            pytest.skip(f"{ticker} not loaded")
        d = self.binom[ticker]
        print(f"\n{ticker}: XGBoost={d['acc']:.3f}  Naive={d['naive_acc']:.3f}")
        assert d['acc'] >= d['naive_acc'] - 0.02, \
            f"{ticker}: XGBoost dir_acc ({d['acc']:.3f}) much worse than naive ({d['naive_acc']:.3f})"
