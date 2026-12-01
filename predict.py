"""Demo CLI: python predict.py http://contoh-url.com  (atau tanpa argumen untuk mode interaktif)"""
import sys

import joblib
import pandas as pd

from features import extract_features

bundle = joblib.load("outputs/model.joblib")
model, cols = bundle["model"], bundle["columns"]


def check(url):
    X = pd.DataFrame([extract_features(url)])[cols]
    p = model.predict_proba(X)[0][1]
    label = "PHISHING" if p >= 0.5 else "AMAN"
    print(f"{label:9s} (skor phishing {p:.2%})  <- {url}")


if len(sys.argv) > 1:
    for u in sys.argv[1:]:
        check(u)
else:
    while True:
        u = input("Masukkan URL (kosong = keluar): ").strip()
        if not u:
            break
        check(u)
