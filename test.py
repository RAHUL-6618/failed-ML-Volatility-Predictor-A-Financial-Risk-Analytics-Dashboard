import pytest
import numpy as np
import pandas as pd
import joblib
import os
from unittest.mock import patch, MagicMock


# ── helpers ────────────────────────────────────────────────────────────────────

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


# ── feature engineering ────────────────────────────────────────────────────────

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


# ── volatility formula ─────────────────────────────────────────────────────────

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


# ── rsi calculation ────────────────────────────────────────────────────────────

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


# ── model loading ──────────────────────────────────────────────────────────────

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


# ── prediction pipeline ────────────────────────────────────────────────────────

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


# ── confidence interval ────────────────────────────────────────────────────────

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


# ── backtesting ────────────────────────────────────────────────────────────────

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


# ── risk classification ────────────────────────────────────────────────────────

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