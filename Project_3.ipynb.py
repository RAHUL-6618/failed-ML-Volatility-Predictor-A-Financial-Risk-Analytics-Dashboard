import streamlit as st
import pandas as pd
import yfinance as yf
import joblib
import numpy as np
import matplotlib.pyplot as plt
from datetime import date, datetime

st.set_page_config(
    page_title=" | ML Volatility Terminal",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Courier+Prime&display=swap');

    .stApp { background-color: #0a0a0a; font-family: 'Courier New', monospace; }

    .bb-header {
        background-color: #FF6600; color: #000000;
        padding: 7px 16px; font-weight: 700; font-size: 13px;
        letter-spacing: 2px; display: flex;
        justify-content: space-between; margin-bottom: 24px;
    }

    .section-label {
        color: #FF6600; font-size: 10px; font-weight: 700;
        letter-spacing: 3px; text-transform: uppercase;
        border-bottom: 1px solid #FF6600; padding-bottom: 4px;
        margin-bottom: 14px; margin-top: 8px;
    }

    .panel {
        background-color: #111111; border: 1px solid #2a2a2a;
        border-top: 2px solid #FF6600; padding: 14px 16px;
    }

    .panel-label { color: #666666; font-size: 9px; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 6px; }
    .panel-value { color: #FF6600; font-size: 26px; font-weight: 700; line-height: 1; }
    .panel-value-green { color: #00FF41; font-size: 26px; font-weight: 700; }

    .badge-low      { background:#003300; color:#00FF41; border:1px solid #00FF41; padding:5px 14px; font-size:12px; font-weight:700; letter-spacing:2px; display:inline-block; }
    .badge-moderate { background:#2b1d00; color:#FF8C00; border:1px solid #FF8C00; padding:5px 14px; font-size:12px; font-weight:700; letter-spacing:2px; display:inline-block; }
    .badge-high     { background:#2b0000; color:#FF3333; border:1px solid #FF3333; padding:5px 14px; font-size:12px; font-weight:700; letter-spacing:2px; display:inline-block; }

    .stTextInput input {
        background-color: #111111 !important; color: #00D4AA!important;
        border: 1px solid #333333 !important;
        font-family: 'Courier New', monospace !important;
        font-size: 16px !important; font-weight: 700 !important;
    }
    .stTextInput label, .stDateInput label {
        color: #666666 !important; font-size: 9px !important;
        letter-spacing: 2px !important; text-transform: uppercase !important;
        font-family: 'Courier New', monospace !important;
    }
    .stButton button {
        background-color: #00D4AA !important; color: #000000 !important;
        border: none !important; font-family: 'Courier New', monospace !important;
        font-weight: 700 !important; letter-spacing: 2px !important;
        font-size: 12px !important;
    }
    .stButton button:hover { background-color: #00A3CC !important; }

    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


loaded_model = joblib.load('volatility_model.joblib')


def engineer_features(df):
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


def predict_volatility(ticker, start_date, end_date):
    try:
        raw = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if raw.empty:
            return None, None
        raw.columns = [col[0] for col in raw.columns]
        raw.dropna(inplace=True)
        data = engineer_features(raw)
        latest = data.iloc[-1].drop(['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d'])
        features = pd.DataFrame(latest).transpose()
        pred = loaded_model.predict(features)
        return pred[0], data
    except Exception:
        return None, None


def risk_badge(vol):
    if vol < 0.15:
        return "LOW", "badge-low", "#00FF41"
    elif vol < 0.30:
        return "MODERATE", "badge-moderate", "#FF8C00"
    else:
        return "HIGH", "badge-high", "#FF3333"


def plot_charts(data, ticker):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.patch.set_facecolor('#0a0a0a')

    for ax in [ax1, ax2]:
        ax.set_facecolor('#111111')
        ax.tick_params(colors='#666666', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
        ax.grid(True, color='#1e1e1e', linewidth=0.6, linestyle='--')

    ax1.plot(data['Close'], color='#FF6600', linewidth=1.2)
    ax1.fill_between(data.index, data['Close'], alpha=0.06, color='#FF6600')
    ax1.set_title(f'{ticker}  —  CLOSE PRICE', fontsize=9, fontfamily='monospace',
                  color='#FF6600', loc='left', pad=8)
    ax1.set_ylabel('USD', fontsize=8, fontfamily='monospace', color='#666666')

    bar_colors = ['#FF3333' if v > 0.30 else '#FF8C00' if v > 0.15 else '#00FF41'
                  for v in data['Volatility_21d']]
    ax2.bar(data.index, data['Volatility_21d'], color=bar_colors, alpha=0.75, width=1)
    ax2.axhline(0.15, color='#FF8C00', linewidth=0.7, linestyle='--', alpha=0.5)
    ax2.axhline(0.30, color='#FF3333', linewidth=0.7, linestyle='--', alpha=0.5)
    ax2.set_title('21D REALIZED VOLATILITY (ANNUALIZED)', fontsize=9,
                  fontfamily='monospace', color='#FF6600', loc='left', pad=8)
    ax2.set_ylabel('VOL', fontsize=8, fontfamily='monospace', color='#666666')
    ax2.set_xlabel('DATE', fontsize=8, fontfamily='monospace', color='#666666')

    plt.tight_layout(pad=1.5)
    return fig


def plot_importance(model, feature_names):
    imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor('#0a0a0a')
    ax.set_facecolor('#111111')

    colors = ['#FF6600' if i == imp.index[-1] else '#2a2a2a' for i in imp.index]
    bars = ax.barh(imp['Feature'], imp['Importance'], color=colors, height=0.55)

    for bar, val in zip(bars, imp['Importance']):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', color='#666666', fontsize=8, fontfamily='monospace')

    ax.tick_params(colors='#666666', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#2a2a2a')
    ax.grid(True, axis='x', color='#1e1e1e', linewidth=0.5, linestyle='--')
    ax.set_title('FEATURE IMPORTANCE', fontsize=9, fontfamily='monospace',
                 color='#FF6600', loc='left')
    ax.set_xlabel('IMPORTANCE SCORE', fontsize=8, fontfamily='monospace', color='#666666')

    plt.tight_layout()
    return fig


# ── header ─────────────────────────────────────────────────────────────────────
now = datetime.now().strftime("%H:%M:%S  %Y-%m-%d")
st.markdown(f"""
<div class="bb-header">
    <span>RAHUL-6618 &nbsp;/&nbsp; ML-VOLATILITY-PREDICTOR</span>
    <span>{now}</span>
</div>
""", unsafe_allow_html=True)

# ── single ticker ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">VOLATILITY FORECAST</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
with col1:
    ticker_input = st.text_input("TICKER SYMBOL", "SPY", key="ticker").upper()
with col2:
    today = date.today()
    start_date = st.date_input("START DATE", today - pd.Timedelta(days=365))
with col3:
    end_date = st.date_input("END DATE", today)
with col4:
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("RUN  ▶")

if run_btn and ticker_input:
    with st.spinner(""):
        pred, data = predict_volatility(ticker_input, start_date, end_date)

    if pred is not None:
        label, badge_class, risk_color = risk_badge(pred)
        lower, upper = pred * 0.96, pred * 1.04

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="panel"><div class="panel-label">PREDICTED VOL</div>'
                        f'<div class="panel-value">{pred:.4f}</div>'
                        f'<div style="color:#00D4AA; font-size:9px; margin-top:6px; letter-spacing:1px;">TICKER 21D VOL · MODEL OUTPUT, NOT VIX </div>'
                        f'</div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="panel"><div class="panel-label">LOWER BOUND  −4%</div>'
                        f'<div class="panel-value-green">{lower:.4f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="panel"><div class="panel-label">UPPER BOUND  +4%</div>'
                        f'<div class="panel-value-green">{upper:.4f}</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="panel"><div class="panel-label">RISK REGIME</div>'
                        f'<div style="margin-top:8px"><span class="{badge_class}">{label}</span></div>'
                        f'</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="section-label">{ticker_input}  —  PRICE & VOLATILITY</div>',
                    unsafe_allow_html=True)
        st.pyplot(plot_charts(data, ticker_input))

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">MODEL DIAGNOSTICS</div>', unsafe_allow_html=True)

        col_imp, col_tbl = st.columns([3, 2])
        with col_imp:
            feature_names = data.drop(
                columns=['Close', 'High', 'Low', 'Open', 'Volume', 'Log_Returns', 'Volatility_21d']
            ).columns
            st.pyplot(plot_importance(loaded_model, feature_names))
        with col_tbl:
            st.markdown('<div class="panel-label" style="margin-bottom:8px;">RECENT DATA</div>',
                        unsafe_allow_html=True)
            st.dataframe(
                data[['Close', 'Volatility_21d', 'RSI_14', 'Momentum_50']].tail(8).round(4),
                use_container_width=True
            )
    else:
        st.error(f"No data returned for {ticker_input}. Check the ticker symbol.")

# ── watchlist scanner ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-label">WATCHLIST SCANNER</div>', unsafe_allow_html=True)

col_w1, col_w2 = st.columns([5, 1])
with col_w1:
    watchlist_input = st.text_input("TICKERS (comma separated)", "SPY, AAPL, TSLA, NVDA, VTI")
with col_w2:
    st.markdown("<br>", unsafe_allow_html=True)
    scan_btn = st.button("SCAN  ▶")

if scan_btn:
    tickers = [t.strip().upper() for t in watchlist_input.split(",") if t.strip()]
    rows = []
    with st.spinner(""):
        for t in tickers:
            p, _ = predict_volatility(t, start_date, end_date)
            if p is not None:
                label, _, _ = risk_badge(p)
                rows.append({
                    "TICKER": t,
                    "PRED VOL": f"{p:.4f}",
                    "LOWER  (−4%)": f"{p * 0.96:.4f}",
                    "UPPER  (+4%)": f"{p * 1.04:.4f}",
                    "REGIME": label
                })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("""
<div style="font-family:'Courier New',monospace; font-size:13px; 
            color:#00D4AA; text-align:center; padding:16px 0;">
    Model trained on SPY 2018–2024 &nbsp;·&nbsp; 
    Generalizes across equities via volatility autocorrelation &nbsp;·&nbsp; 
    Backtest R² 0.9492
</div>
""", unsafe_allow_html=True)

        