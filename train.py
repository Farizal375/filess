"""Training + evaluasi model deteksi phishing URL.

Pemakaian:
    python train.py --data dataset.csv --url-col URL --label-col Label

Label yang dikenali sebagai phishing: bad, phishing, malicious, 1, -1 (lihat PHISH_LABELS).
"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_features

PHISH_LABELS = {"bad", "phishing", "malicious", "malware", "defacement", "1", "-1"}


def load_data(path, url_col, label_col, max_rows):
    df = pd.read_csv(path)
    df = df[[url_col, label_col]].dropna().drop_duplicates(subset=url_col)
    df["y"] = df[label_col].astype(str).str.lower().str.strip().isin(PHISH_LABELS).astype(int)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    return df.rename(columns={url_col: "url"})[["url", "y"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--url-col", default="URL")
    ap.add_argument("--label-col", default="Label")
    ap.add_argument("--max-rows", type=int, default=100000, help="batasi data biar training cepat")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_data(args.data, args.url_col, args.label_col, args.max_rows)
    print(f"Jumlah data: {len(df)} | phishing: {df.y.sum()} | aman: {(df.y == 0).sum()}")

    X = pd.DataFrame([extract_features(u) for u in df.url])
    X_tr, X_te, y_tr, y_te, url_tr, url_te = train_test_split(
        X, df.y, df.url, test_size=0.2, stratify=df.y, random_state=42)

    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }

    results, best_name, best_f1, best_pred = {}, None, -1, None
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        r = {
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
        }
        results[name] = r
        print(f"\n=== {name} ===")
        print(classification_report(y_te, pred, target_names=["aman", "phishing"]))
        if r["f1"] > best_f1:
            best_name, best_f1, best_pred = name, r["f1"], pred

    best = models[best_name]
    print(f"\nModel terbaik: {best_name} (F1={best_f1:.4f})")

    # Confusion matrix
    cm = confusion_matrix(y_te, best_pred)
    ConfusionMatrixDisplay(cm, display_labels=["aman", "phishing"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.savefig(f"{args.out}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance (kalau Random Forest)
    if best_name == "RandomForest":
        imp = pd.Series(best.feature_importances_, index=X.columns).sort_values()
        imp.tail(10).plot(kind="barh", title="10 fitur paling berpengaruh")
        plt.savefig(f"{args.out}/feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Analisis false positive / false negative
    err = pd.DataFrame({"url": url_te.values, "actual": y_te.values, "pred": best_pred})
    fp = err[(err.actual == 0) & (err.pred == 1)]
    fn = err[(err.actual == 1) & (err.pred == 0)]
    fp.head(50).to_csv(f"{args.out}/false_positives.csv", index=False)
    fn.head(50).to_csv(f"{args.out}/false_negatives.csv", index=False)
    print(f"False positive: {len(fp)} | False negative: {len(fn)} (contoh disimpan di folder {args.out}/)")

    with open(f"{args.out}/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results,
                   "confusion_matrix": cm.tolist()}, f, indent=2)
    joblib.dump({"model": best, "columns": list(X.columns)}, f"{args.out}/model.joblib")
    print("Model disimpan ke", f"{args.out}/model.joblib")


if __name__ == "__main__":
    main()
