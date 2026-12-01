"""Demo web sederhana. Jalankan: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from features import extract_features

bundle = joblib.load("outputs/model.joblib")
model, cols = bundle["model"], bundle["columns"]

st.title("Detektor Phishing URL")
st.caption("Proyek Final Keamanan Informasi - Defensive AI")
url = st.text_input("Masukkan URL:")
if url:
    feats = extract_features(url)
    p = model.predict_proba(pd.DataFrame([feats])[cols])[0][1]
    if p >= 0.5:
        st.error(f"Terindikasi PHISHING (skor {p:.2%})")
    else:
        st.success(f"Terindikasi aman (skor phishing {p:.2%})")
    with st.expander("Fitur yang diekstrak"):
        st.json(feats)
