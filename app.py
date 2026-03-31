# =============================================================================
# CREDIT CARD FRAUD DETECTION — STREAMLIT APP (Simple)
# Run: streamlit run app.py
# =============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib, json, os

st.set_page_config(page_title="Fraud Detector", page_icon="🛡️", layout="centered")

# ── Simple CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.fraud-box {
    background: #fff1f1; border: 2px solid #e74c3c;
    border-radius: 12px; padding: 24px; text-align: center; margin-top: 16px;
}
.legit-box {
    background: #f0fff4; border: 2px solid #2ecc71;
    border-radius: 12px; padding: 24px; text-align: center; margin-top: 16px;
}
.header { text-align: center; padding: 10px 0 20px 0; }
</style>
""", unsafe_allow_html=True)

# ── Header
st.markdown('<div class="header"><h1>🛡️ Credit Card Fraud Detector</h1><p>Enter transaction details to predict if it is <b>Fraudulent</b> or <b>Legitimate</b></p></div>', unsafe_allow_html=True)
st.markdown("---")

# ── Load models
@st.cache_resource
def load_artifacts():
    required = ['models/best_model.pkl', 'models/scaler.pkl',
                'models/selector.pkl',   'models/feature_cols.pkl',
                'models/model_meta.json']
    missing = [f for f in required if not os.path.exists(f)]
    if missing:
        return None, missing
    art = {
        'model':    joblib.load('models/best_model.pkl'),
        'scaler':   joblib.load('models/scaler.pkl'),
        'selector': joblib.load('models/selector.pkl'),
        'features': joblib.load('models/feature_cols.pkl'),
    }
    with open('models/model_meta.json') as f:
        art['meta'] = json.load(f)
    return art, []

art, missing = load_artifacts()

if missing:
    st.error(f"⚠️ Model files not found: {missing}")
    st.info("Place your `models/` folder (downloaded from Colab) inside this project directory, then refresh.")
    st.stop()

meta = art['meta']

# Show model info
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model",     meta['best_model'][:16])
c2.metric("F1-Score",  f"{meta['f1']:.4f}")
c3.metric("ROC-AUC",   f"{meta['roc_auc']:.4f}")
c4.metric("Precision", f"{meta.get('precision', 'N/A')}")
st.markdown("---")

# ── Sample buttons
st.markdown("### 🎲 Quick Fill (Optional)")
col_a, col_b = st.columns(2)
fill_fraud = col_a.button("🔴 Load Fraud Sample")
fill_legit = col_b.button("🟢 Load Legit Sample")

FRAUD_VALS = {
    'Time': 406.0, 'Amount': 122.21,
    'V1':-2.31,'V2':1.95,'V3':-1.61,'V4':3.99,'V5':-0.52,'V6':-1.43,
    'V7':-2.83,'V8':1.39,'V9':-0.76,'V10':-0.50,'V11':-1.16,'V12':-1.96,
    'V13':0.06,'V14':-4.44,'V15':0.47,'V16':-2.32,'V17':-3.27,'V18':-1.24,
    'V19':0.27,'V20':-0.70,'V21':-0.18,'V22':-0.50,'V23':0.08,'V24':0.19,
    'V25':0.13,'V26':-0.26,'V27':0.04,'V28':-0.01
}
LEGIT_VALS = {
    'Time': 14823.0, 'Amount': 2.69,
    'V1':1.19,'V2':0.27,'V3':0.17,'V4':0.45,'V5':0.06,'V6':-0.08,
    'V7':-0.08,'V8':0.09,'V9':-0.26,'V10':-0.17,'V11':1.61,'V12':1.07,
    'V13':0.49,'V14':-0.14,'V15':0.64,'V16':0.46,'V17':-0.11,'V18':-0.18,
    'V19':-0.15,'V20':-0.07,'V21':-0.23,'V22':-0.64,'V23':0.10,'V24':-0.34,
    'V25':0.17,'V26':0.13,'V27':-0.01,'V28':0.01
}

def update_inputs(sample):
    st.session_state['inp_time'] = float(sample['Time'])
    st.session_state['inp_amount'] = float(sample['Amount'])
    for idx in range(1, 29):
        st.session_state[f'inp_v{idx}'] = float(sample.get(f'V{idx}', 0.0))
    st.session_state.vals = sample.copy()

if 'vals' not in st.session_state:
    update_inputs(LEGIT_VALS)

if fill_fraud:
    update_inputs(FRAUD_VALS)
if fill_legit:
    update_inputs(LEGIT_VALS)

# ── INPUT FORM
st.markdown("### 📝 Enter Transaction Details")

with st.form("predict_form"):
    col1, col2 = st.columns(2)
    with col1:
        time_val   = st.number_input("Time (seconds)", min_value=0.0, max_value=200000.0,
                                     step=1.0, format="%.0f", key="inp_time")
    with col2:
        amount_val = st.number_input("Amount ($)", min_value=0.0, max_value=30000.0,
                                     step=0.01, format="%.2f", key="inp_amount")

    st.markdown("**PCA Features V1–V28** *(anonymized transaction features)*")

    v_vals = {}
    for row_start in range(1, 29, 7):
        cols = st.columns(7)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx > 28: break
            with col:
                v_vals[f'V{idx}'] = st.number_input(
                    f"V{idx}", step=0.001, format="%.4f", key=f"inp_v{idx}"
                )

    st.markdown("")
    submitted = st.form_submit_button("🔍 Predict Transaction", use_container_width=True, type="primary")

# ── PREDICTION
if submitted:
    feature_cols = art['features']
    pca_cols     = [f'V{i}' for i in range(1, 29)]

    # Build feature row (must match notebook exactly)
    row = {fc: v_vals[fc] for fc in pca_cols}
    row['Amount_log']  = np.log1p(amount_val)
    hour               = (time_val % 86400) / 3600
    row['Hour_sin']    = np.sin(2 * np.pi * hour / 24)
    row['Hour_cos']    = np.cos(2 * np.pi * hour / 24)
    row['Amount_norm'] = (amount_val - 88.35) / 250.12  # dataset mean/std

    X_input  = pd.DataFrame([[row[fc] for fc in feature_cols]], columns=feature_cols)
    X_scaled = art['scaler'].transform(X_input)
    X_sel    = art['selector'].transform(X_scaled)

    prob = art['model'].predict_proba(X_sel)[0][1]
    pred = int(prob >= 0.50)

    st.markdown("---")
    st.markdown("### 🎯 Result")

    if pred == 1:
        st.markdown(f"""
        <div class="fraud-box">
            <h2 style="color:#c0392b; margin:0">🚨 FRAUDULENT TRANSACTION</h2>
            <p style="font-size:1.1rem; margin-top:8px; color:#c0392b">
                Fraud Probability: <strong>{prob*100:.2f}%</strong>
            </p>
            <p style="color:#888; margin:0">This transaction has been flagged as likely fraudulent. Manual review recommended.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="legit-box">
            <h2 style="color:#27ae60; margin:0">✅ LEGITIMATE TRANSACTION</h2>
            <p style="font-size:1.1rem; margin-top:8px; color:#27ae60">
                Fraud Probability: <strong>{prob*100:.2f}%</strong>
            </p>
            <p style="color:#888; margin:0">Transaction appears to be legitimate and safe to process.</p>
        </div>
        """, unsafe_allow_html=True)

    # Progress bar as gauge
    st.markdown("")
    st.write(f"**Fraud Probability Score: {prob*100:.2f}%**")
    st.progress(float(prob))
    st.caption("0% = Definitely Legitimate  |  50% = Threshold  |  100% = Definitely Fraud")
