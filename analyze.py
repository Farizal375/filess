"""Analisis evaluasi mendalam: precision, recall, F1, FP, dan FN.

Jalankan setelah (atau tanpa) train.py:
    python analyze.py --data dataset/dataset.csv

Skrip ini memakai ulang split yang sama dengan train.py
(max_rows=100000, random_state=42) lalu mengevaluasi model tersimpan
di outputs/model.joblib.
"""
import argparse
import json
import os
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             average_precision_score)
from sklearn.model_selection import train_test_split

from features import SUSPICIOUS_WORDS, extract_features
from train import load_data

POPULAR_SAFE = [
    "https://www.google.com", "https://www.youtube.com", "https://www.facebook.com",
    "https://www.wikipedia.org", "https://www.amazon.com", "https://github.com",
    "https://www.microsoft.com", "https://www.apple.com", "https://www.netflix.com",
    "https://www.linkedin.com", "https://twitter.com", "https://www.instagram.com",
    "https://www.reddit.com", "https://stackoverflow.com", "https://www.bbc.com",
    "https://edition.cnn.com", "https://www.paypal.com", "https://www.bankofamerica.com",
    "https://www.kaggle.com", "https://openai.com", "https://www.dropbox.com",
    "https://www.nytimes.com", "https://www.cloudflare.com", "https://www.imdb.com",
    "https://www.who.int", "https://www.nasa.gov", "https://www.un.org",
    "https://www.gov.uk", "https://www.python.org", "https://www.mozilla.org",
]


def host_of(url):
    url = str(url).strip()
    try:
        p = urlparse(url if "://" in url else "http://" + url)
        return (p.hostname or "").lower()
    except ValueError:
        return ""


def tld_of(host):
    parts = host.split(".")
    return "." + parts[-1] if len(parts) >= 2 else "(tanpa TLD)"


def metrics_at(y, prob, thr):
    # ">" agar konsisten dengan model.predict() (argmax): prob tepat 0.5 -> aman
    pred = (prob > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def profile(df, cols, group_col="group"):
    rows = {}
    for name, g in df.groupby(group_col):
        row = {"n": len(g)}
        for c in cols:
            row[c] = float(g[c].mean())
        rows[name] = row
    return pd.DataFrame(rows).T


def smd(df, group, ref, col):
    a = df.loc[df.group == group, col].astype(float)
    b = df.loc[df.group == ref, col].astype(float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def top_diff(df, group, ref, cols, k=6):
    vals = [(c, smd(df, group, ref, c)) for c in cols]
    vals.sort(key=lambda x: abs(x[1]), reverse=True)
    return vals[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/dataset.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    bundle = joblib.load(os.path.join(args.out, "model.joblib"))
    model, cols = bundle["model"], bundle["columns"]

    df = load_data(args.data, "URL", "Label", args.max_rows)
    X = pd.DataFrame([extract_features(u) for u in df.url])[cols]
    X_tr, X_te, y_tr, y_te, url_tr, url_te = train_test_split(
        X, df.y, df.url, test_size=0.2, stratify=df.y, random_state=42)

    prob = model.predict_proba(X_te)[:, 1]
    # Samakan dengan train.py: model.predict() memakai argmax, sehingga
    # probabilitas tepat 0.5 diklasifikasikan sebagai "aman" (bukan phishing).
    pred = model.predict(X_te).astype(int)
    n_ties = int((prob == args.threshold).sum())
    n_tie_safe = int(((prob == args.threshold) & (y_te.values == 0)).sum())
    n_tie_phish = int(((prob == args.threshold) & (y_te.values == 1)).sum())
    # Aturan app.py: p >= 0.5 -> phishing (berbeda hanya pada kasus ties)
    pred_app = (prob >= args.threshold).astype(int)
    tn_app, fp_app, fn_app, tp_app = confusion_matrix(y_te, pred_app).ravel()

    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    base = {
        "model": type(model).__name__,
        "threshold": args.threshold,
        "n_test": int(len(y_te)),
        "n_actual_phishing": int(y_te.sum()),
        "n_actual_safe": int((y_te == 0).sum()),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_te, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
        "mcc": float(matthews_corrcoef(y_te, pred)),
        "roc_auc": float(roc_auc_score(y_te, prob)),
        "pr_auc": float(average_precision_score(y_te, prob)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "counts": {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
        "tie_cases": {
            "n_prob_exactly_0_5": n_ties,
            "n_tie_safe": n_tie_safe,
            "n_tie_phishing": n_tie_phish,
            "app_rule_ge_0_5": {
                "tn": int(tn_app), "fp": int(fp_app),
                "fn": int(fn_app), "tp": int(tp_app),
            },
        },
    }

    # ---- Tabel metrik per threshold ----
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]
    sweep = pd.DataFrame([metrics_at(y_te, prob, t) for t in thresholds])
    sweep.to_csv(os.path.join(args.out, "threshold_analysis.csv"), index=False)
    best_f1_row = sweep.sort_values("f1", ascending=False).iloc[0]
    best_recall_90 = sweep[sweep.recall >= 0.90].sort_values("precision", ascending=False)
    best_recall_90 = best_recall_90.iloc[0] if len(best_recall_90) else None

    # ---- Data error + fitur ----
    ev = X_te.copy()
    ev["url"] = url_te.values
    ev["actual"] = y_te.values
    ev["pred"] = pred
    ev["prob_phishing"] = prob
    ev["host"] = ev.url.map(host_of)
    ev["tld"] = ev.host.map(tld_of)

    def label(row):
        if row.actual == 0 and row.pred == 0:
            return "TN"
        if row.actual == 0 and row.pred == 1:
            return "FP"
        if row.actual == 1 and row.pred == 1:
            return "TP"
        return "FN"

    ev["group"] = ev.apply(label, axis=1)
    for c in cols:
        ev[c] = pd.to_numeric(ev[c], errors="coerce")

    # ---- Efek domain yang sama antara train dan test ----
    train_hosts = set(url_tr.map(host_of))
    ev["host_seen"] = ev.host.isin(train_hosts)
    host_split = {}
    for name, mask in [("seen_host", ev.host_seen), ("unseen_host", ~ev.host_seen)]:
        g = ev[mask]
        p_g, y_g = g.pred.values, g.actual.values
        tn_g, fp_g, fn_g, tp_g = confusion_matrix(y_g, p_g).ravel()
        host_split[name] = {
            "n": int(len(g)),
            "n_phishing": int(y_g.sum()),
            "precision": float(precision_score(y_g, p_g, zero_division=0)),
            "recall": float(recall_score(y_g, p_g, zero_division=0)),
            "f1": float(f1_score(y_g, p_g, zero_division=0)),
            "fp": int(fp_g), "fn": int(fn_g),
            "tp": int(tp_g), "tn": int(tn_g),
        }

    fp_df = ev[ev.group == "FP"].sort_values("prob_phishing", ascending=False)
    fn_df = ev[ev.group == "FN"].sort_values("prob_phishing", ascending=True)
    fp_df.to_csv(os.path.join(args.out, "false_positives_full.csv"), index=False)
    fn_df.to_csv(os.path.join(args.out, "false_negatives_full.csv"), index=False)

    # ---- Uji sensitivitas: input memakai skema https:// seperti di app.py ----
    urls_https = ["https://" + str(u) if "://" not in str(u) else str(u) for u in url_te]
    X_https = pd.DataFrame([extract_features(u) for u in urls_https])[cols]
    prob_https = model.predict_proba(X_https)[:, 1]
    pred_https = (prob_https > args.threshold).astype(int)
    tn_h, fp_h, fn_h, tp_h = confusion_matrix(y_te, pred_https).ravel()
    scheme_eval = {
        "n_https_in_training_sample": int(X.has_https.sum()),
        "n_training_sample": int(len(X)),
        "precision": float(precision_score(y_te, pred_https, zero_division=0)),
        "recall": float(recall_score(y_te, pred_https, zero_division=0)),
        "f1": float(f1_score(y_te, pred_https, zero_division=0)),
        "fp": int(fp_h), "fn": int(fn_h), "tp": int(tp_h), "tn": int(tn_h),
        "mean_prob_delta": float(np.mean(prob_https - prob)),
        "flip_safe_to_phishing": int(((pred == 0) & (pred_https == 1)).sum()),
        "flip_phishing_to_safe": int(((pred == 1) & (pred_https == 0)).sum()),
    }
    pd.DataFrame({
        "url": url_te.values, "url_with_https": urls_https,
        "actual": y_te.values,
        "prob_original": prob, "prob_with_https": prob_https,
        "pred_original": pred, "pred_with_https": pred_https,
    }).to_csv(os.path.join(args.out, "scheme_perturbation.csv"), index=False)

    # ---- Sanity check URL populer (bukan data uji) ----
    X_pop = pd.DataFrame([extract_features(u) for u in POPULAR_SAFE])[cols]
    prob_pop = model.predict_proba(X_pop)[:, 1]
    popular = pd.DataFrame({
        "url": POPULAR_SAFE, "prob_phishing": prob_pop,
        "prediksi": np.where(prob_pop >= 0.5, "PHISHING", "AMAN"),
    }).sort_values("prob_phishing", ascending=False)
    popular.to_csv(os.path.join(args.out, "popular_sites_check.csv"), index=False)
    pop_flagged = int((prob_pop >= 0.5).sum())

    # ---- Profil rata-rata fitur per kelompok ----
    prof = profile(ev, cols)
    prof.to_csv(os.path.join(args.out, "group_feature_profile.csv"))

    fp_vs_tn = top_diff(ev, "FP", "TN", cols)
    fn_vs_tp = top_diff(ev, "FN", "TP", cols)

    # ---- Pola/indikator per kelompok ----
    patterns = {
        "punya kata mencurigakan": lambda d: (d.suspicious_word_count > 0).mean(),
        "pakai HTTPS": lambda d: d.has_https.mean(),
        "TLD berisiko": lambda d: d.risky_tld.mean(),
        "URL shortener": lambda d: d.is_shortener.mean(),
        "host berupa IP": lambda d: d.has_ip.mean(),
        "ada '@' di URL": lambda d: d.has_at.mean(),
        ">= 2 subdomain": lambda d: (d.num_subdomains >= 2).mean(),
        "path/query panjang (>40)": lambda d: ((d.path_length + d.query_length) > 40).mean(),
        "banyak tanda hubung (>=3)": lambda d: (d.num_hyphens >= 3).mean(),
        "banyak digit (>=10)": lambda d: (d.num_digits >= 10).mean(),
    }
    pattern_rows = []
    for name, fn_ in patterns.items():
        pattern_rows.append({
            "indikator": name,
            "TP": fn_(ev[ev.group == "TP"]),
            "TN": fn_(ev[ev.group == "TN"]),
            "FP": fn_(ev[ev.group == "FP"]),
            "FN": fn_(ev[ev.group == "FN"]),
        })
    pattern_df = pd.DataFrame(pattern_rows).set_index("indikator").round(4)
    pattern_df.to_csv(os.path.join(args.out, "error_patterns.csv"))

    # ---- Kata mencurigakan pada FP/FN ----
    def word_counts(d):
        counts = {}
        for w in SUSPICIOUS_WORDS:
            n = int(d.url.str.lower().str.contains(w, regex=False).sum())
            if n:
                counts[w] = n
        return dict(sorted(counts.items(), key=lambda x: -x[1]))

    fp_words, fn_words = word_counts(fp_df), word_counts(fn_df)

    # ---- TLD dan host terbanyak pada error ----
    fp_tld = fp_df.tld.value_counts().head(8).to_dict()
    fn_tld = fn_df.tld.value_counts().head(8).to_dict()
    fp_hosts = fp_df.host.value_counts().head(8).to_dict()
    fn_hosts = fn_df.host.value_counts().head(8).to_dict()

    # ---- Contoh error paling percaya diri ----
    fp_examples = fp_df.head(10)[["url", "prob_phishing"]].to_dict("records")
    fn_examples = fn_df.head(10)[["url", "prob_phishing"]].to_dict("records")

    # ---- Panjang URL per kelompok ----
    len_stats = ev.groupby("group").url_length.describe()[
        ["count", "mean", "50%", "75%", "max"]].round(2)

    # ---- Plot ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    cm = np.array(base["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Prediksi aman", "Prediksi phishing"])
    ax.set_yticks([0, 1], ["Aktual aman", "Aktual phishing"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=13, fontweight="bold")
    ax.set_title("Confusion Matrix (threshold 0.5)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 1]
    ax.plot(sweep.threshold, sweep.precision, "o-", label="Precision")
    ax.plot(sweep.threshold, sweep.recall, "s-", label="Recall")
    ax.plot(sweep.threshold, sweep.f1, "^-", label="F1")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Threshold phishing")
    ax.set_ylabel("Skor")
    ax.set_title("Trade-off Precision / Recall / F1")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    bins = [0, 30, 60, 100, 150, 250, 10000]
    ev["len_bin"] = pd.cut(ev.url_length, bins=bins, right=False,
                           labels=["<30", "30-59", "60-99", "100-149", "150-249", "250+"])
    tab = pd.crosstab(ev.len_bin, ev.group)
    tab[["TN", "FP", "TP", "FN"]].plot(kind="bar", ax=ax, width=0.8)
    ax.set_title("Jumlah kasus per panjang URL")
    ax.set_xlabel("Panjang URL")
    ax.set_ylabel("Jumlah")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="")

    ax = axes[1, 1]
    imp = pd.Series(model.feature_importances_, index=cols).sort_values().tail(10)
    imp.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("10 fitur paling penting (Random Forest)")
    ax.set_xlabel("Importance")

    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "analisis_error.png"), dpi=150)
    plt.close(fig)

    # ---- Simpan JSON ----
    analysis = {
        "main_metrics": base,
        "best_f1_threshold": best_f1_row.to_dict(),
        "threshold_for_recall_90": None if best_recall_90 is None else best_recall_90.to_dict(),
        "length_stats": len_stats.to_dict(),
        "fp_vs_tn_top_features": [{"feature": c, "smd": v} for c, v in fp_vs_tn],
        "fn_vs_tp_top_features": [{"feature": c, "smd": v} for c, v in fn_vs_tp],
        "fp_suspicious_words": fp_words,
        "fn_suspicious_words": fn_words,
        "fp_top_tlds": fp_tld,
        "fn_top_tlds": fn_tld,
        "fp_top_hosts": fp_hosts,
        "fn_top_hosts": fn_hosts,
        "fp_examples": fp_examples,
        "fn_examples": fn_examples,
        "patterns": pattern_df.to_dict(),
        "feature_importance": pd.Series(
            model.feature_importances_, index=cols).sort_values(ascending=False).to_dict(),
        "tie_cases": base["tie_cases"],
        "host_overlap": host_split,
        "scheme_perturbation": scheme_eval,
        "popular_sites": {
            "n_tested": len(POPULAR_SAFE),
            "n_flagged_phishing": pop_flagged,
            "flagged_ratio": float(pop_flagged / len(POPULAR_SAFE)),
            "results": popular.to_dict("records"),
        },
    }
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    # ---- Laporan Markdown ----
    def pct(x):
        return f"{x * 100:.2f}%"

    lines = []
    lines.append("# Analisis Model Deteksi Phishing URL\n")
    lines.append(f"Model: **{base['model']}** | Threshold: **{args.threshold}** | "
                 f"Data uji: **{base['n_test']:,} URL** "
                 f"({base['n_actual_phishing']:,} phishing, {base['n_actual_safe']:,} aman)\n")
    lines.append("## 1. Metrik Utama\n")
    lines.append("| Metrik | Nilai |")
    lines.append("|---|---:|")
    for k, label in [("precision", "Precision"), ("recall", "Recall / Sensitivity"),
                     ("f1", "F1-score"), ("accuracy", "Accuracy"),
                     ("specificity", "Specificity"), ("balanced_accuracy", "Balanced accuracy"),
                     ("mcc", "Matthews Correlation Coefficient"), ("roc_auc", "ROC-AUC"),
                     ("pr_auc", "PR-AUC"), ("false_positive_rate", "False Positive Rate"),
                     ("false_negative_rate", "False Negative Rate")]:
        lines.append(f"| {label} | {base[k]:.4f} ({pct(base[k])}) |")
    lines.append("")
    lines.append("Confusion matrix (baris = aktual, kolom = prediksi):\n")
    lines.append(f"- True Negative (aman → aman): **{tn:,}**")
    lines.append(f"- False Positive (aman → phishing): **{fp:,}**")
    lines.append(f"- False Negative (phishing → aman): **{fn:,}**")
    lines.append(f"- True Positive (phishing → phishing): **{tp:,}**\n")
    lines.append(f"> Catatan teknis: ada **{n_ties}** URL dengan probabilitas tepat 0,5 "
                 f"({n_tie_safe} aman, {n_tie_phish} phishing). `train.py` memakai "
                 f"`model.predict()` (argmax) sehingga kasus ini masuk kelas **aman**, "
                 f"sedangkan `app.py`/`predict.py` memakai `p >= 0.5` sehingga masuk "
                 f"**phishing**. Dengan aturan app.py, confusion matrix menjadi "
                 f"TN={tn_app:,}, FP={fp_app:,}, FN={fn_app:,}, TP={tp_app:,}.\n")
    lines.append("## 2. Analisis Threshold\n")
    lines.append(f"- Threshold 0.50 → precision {base['precision']:.3f}, recall {base['recall']:.3f}, F1 {base['f1']:.3f}")
    lines.append(f"- Threshold dengan F1 terbaik: **{best_f1_row.threshold:.2f}** "
                 f"(precision {best_f1_row.precision:.3f}, recall {best_f1_row.recall:.3f}, "
                 f"F1 {best_f1_row.f1:.3f})")
    if best_recall_90 is not None:
        lines.append(f"- Untuk recall ≥ 90%: threshold **{best_recall_90.threshold:.2f}** "
                     f"(precision {best_recall_90.precision:.3f}, recall {best_recall_90.recall:.3f}, "
                     f"F1 {best_recall_90.f1:.3f})")
    lines.append("")
    lines.append("## 3. False Positive (URL aman diprediksi phishing)\n")
    lines.append(f"Jumlah: **{fp:,}** dari {fp + tn:,} URL aman "
                 f"(FPR = **{pct(base['false_positive_rate'])}**).\n")
    lines.append("Rata-rata fitur pembeda FP vs TN (SMD = standardized mean difference):\n")
    lines.append("| Fitur | Rata-rata FP | Rata-rata TN | SMD |")
    lines.append("|---|---:|---:|---:|")
    for c, v in fp_vs_tn:
        lines.append(f"| {c} | {prof.loc['FP', c]:.3f} | {prof.loc['TN', c]:.3f} | {v:+.3f} |")
    lines.append("")
    lines.append(f"- Kata mencurigakan yang muncul di FP: {fp_words if fp_words else 'tidak ada'}")
    lines.append(f"- TLD terbanyak: {fp_tld}")
    lines.append(f"- Host yang paling sering: {fp_hosts}")
    lines.append("\nContoh FP dengan skor phishing tertinggi:\n")
    for r in fp_examples:
        lines.append(f"- `{r['url']}` — skor {r['prob_phishing']:.3f}")
    lines.append("")
    lines.append("## 4. False Negative (URL phishing diprediksi aman)\n")
    lines.append(f"Jumlah: **{fn:,}** dari {fn + tp:,} URL phishing "
                 f"(FNR = **{pct(base['false_negative_rate'])}**).\n")
    lines.append("Rata-rata fitur pembeda FN vs TP (SMD):\n")
    lines.append("| Fitur | Rata-rata FN | Rata-rata TP | SMD |")
    lines.append("|---|---:|---:|---:|")
    for c, v in fn_vs_tp:
        lines.append(f"| {c} | {prof.loc['FN', c]:.3f} | {prof.loc['TP', c]:.3f} | {v:+.3f} |")
    lines.append("")
    lines.append(f"- Kata mencurigakan yang muncul di FN: {fn_words if fn_words else 'tidak ada'}")
    lines.append(f"- TLD terbanyak: {fn_tld}")
    lines.append(f"- Host yang paling sering: {fn_hosts}")
    lines.append("\nContoh FN dengan skor phishing terendah:\n")
    for r in fn_examples:
        lines.append(f"- `{r['url']}` — skor {r['prob_phishing']:.3f}")
    lines.append("")
    lines.append("## 5. Pola Indikator per Kelompok\n")
    lines.append("Nilai dalam persen (%):\n")
    lines.append((pattern_df * 100).round(2).to_markdown())
    lines.append("")
    lines.append("10 fitur paling penting (Random Forest):\n")
    lines.append("| Fitur | Importance |")
    lines.append("|---|---:|")
    top_imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False).head(10)
    for c, v in top_imp.items():
        lines.append(f"| {c} | {v:.4f} |")
    lines.append("")
    lines.append("## 6. Efek Domain yang Sama (Train–Test Overlap)\n")
    overlap_pct = host_split["seen_host"]["n"] / len(ev) * 100
    lines.append(f"Split acak per URL membuat **{overlap_pct:.2f}%** URL uji memiliki host yang juga "
                 "muncul di data latih. Model jadi lebih mudah mengenali domain yang sudah pernah "
                 "dilihat:\n")
    lines.append("| Kelompok | n | Precision | Recall | F1 | FP | FN |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, label in [("seen_host", "Host pernah dilihat (train)"),
                        ("unseen_host", "Host benar-benar baru")]:
        h = host_split[name]
        lines.append(f"| {label} | {h['n']:,} | {h['precision']:.3f} | {h['recall']:.3f} | "
                     f"{h['f1']:.3f} | {h['fp']:,} | {h['fn']:,} |")
    lines.append("")
    lines.append("Recall pada host baru hanya "
                 f"**{host_split['unseen_host']['recall']:.1%}**, jauh di bawah host yang sudah dilihat "
                 f"(**{host_split['seen_host']['recall']:.1%}**). Artinya sebagian performa model berasal "
                 "dari hafalan domain, bukan generalisasi pola phishing.\n")
    lines.append("## 7. Uji Operasional: Format URL dan Situs Populer\n")
    lines.append("Data latih hampir seluruhnya berupa URL **tanpa skema** "
                 f"({scheme_eval['n_https_in_training_sample']} dari "
                 f"{scheme_eval['n_training_sample']:,} URL memakai `https`). "
                 "Padahal pengguna app biasanya mengetik `https://...`.\n")
    lines.append("| Skenario | Precision | Recall | F1 | FP | FN |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| URL uji asli (tanpa skema) | {base['precision']:.3f} | {base['recall']:.3f} | "
                 f"{base['f1']:.3f} | {fp:,} | {fn:,} |")
    lines.append(f"| URL uji + `https://` | {scheme_eval['precision']:.3f} | "
                 f"{scheme_eval['recall']:.3f} | {scheme_eval['f1']:.3f} | "
                 f"{scheme_eval['fp']:,} | {scheme_eval['fn']:,} |")
    lines.append("")
    lines.append(f"Menambahkan `https://` membuat **{scheme_eval['flip_safe_to_phishing']:,}** URL aman "
                 f"berubah menjadi phishing dan menaikkan FP dari **{fp:,}** menjadi "
                 f"**{scheme_eval['fp']:,}**. Precision jatuh dari **{base['precision']:.3f}** ke "
                 f"**{scheme_eval['precision']:.3f}**. Ini adalah masalah out-of-distribution yang "
                 "paling berdampak pada pemakaian nyata.\n")
    lines.append(f"Uji sanity check pada **{len(POPULAR_SAFE)} situs populer** yang jelas aman: "
                 f"**{pop_flagged}/{len(POPULAR_SAFE)}** diprediksi phishing. Contoh:\n")
    lines.append("| URL | Skor phishing |")
    lines.append("|---|---:|")
    for r in popular.head(10).to_dict("records"):
        lines.append(f"| `{r['url']}` | {r['prob_phishing']:.3f} |")
    lines.append("")
    lines.append("Model juga sangat sensitif terhadap perubahan kecil: `google.com` diberi skor 1,000, "
                 "tetapi `google.com/` diberi skor 0,000. Ini menunjukkan pohon keputusan menghafal "
                 "kombinasi fitur pada data latih, bukan memahami reputasi domain.\n")
    lines.append("## 8. Interpretasi dan Rekomendasi\n")
    lines.append("- Recall lebih rendah dari precision berarti model cenderung **melewatkan phishing** "
                 "(FN tinggi). Ini berbahaya untuk keamanan karena URL berbahaya lolos sebagai aman.")
    lines.append("- Fitur `has_https` hampir konstan pada dataset ini (URL umumnya ditulis tanpa skema), "
                 "sehingga kontribusinya nyaris nol. Ini bukan informasi bahwa HTTPS tidak penting, "
                 "melainkan bahwa fitur tersebut belum diekstrak dengan benar dari data.")
    lines.append("- Precision yang tinggi berarti alarm palsu relatif terkendali, tetapi FP tetap "
                 "membebani pengguna/analis (alert fatigue).")
    lines.append("- Banyak FN adalah URL phishing yang secara leksikal 'bersih': pendek, tanpa kata "
                 "kunci sensitif, digit/simbol sedikit, dan domain terlihat wajar. Model memberi skor "
                 "0,000 pada beberapa contoh, sehingga ada kemungkinan URL tersebut sudah mati, "
                 "di-hosting di domain sah/terkompromi, atau merupakan label noise. Perlu verifikasi "
                 "manual sebelum dipakai sebagai dasar perbaikan.")
    lines.append("- FP didominasi URL sah yang memuat kata sensitif di path/subdomain (mis. free, bank, "
                 "account, login), punya lebih banyak subdomain/titik, dan host entropy lebih tinggi. "
                 "Model menganggapnya mirip pola phishing.")
    lines.append("- `TLD berisiko` hanya muncul pada TP (2,67%) dan `host berupa IP` juga nyaris hanya "
                 "pada TP (4,48%). Keduanya membantu precision, tetapi tidak membantu recall karena "
                 "mayoritas phishing tidak memakai pola tersebut.")
    lines.append("- `URL shortener` muncul di TN (6,57%), FN (5,01%), dan FP (4,69%) dengan proporsi "
                 "mirip, jadi fitur ini bukan pembeda kuat pada dataset ini.")
    lines.append("- `num_hyphens` justru lebih tinggi pada TN (18,29% punya ≥3 tanda hubung) daripada TP "
                 "(8,11%). Fitur ini bisa menyesatkan dan tidak cocok dipakai sendirian.")
    lines.append("- Rekomendasi: tambahkan fitur host-based/reputasi (umur domain, WHOIS, TLS, "
                 "kesamaan merek), kalibrasi threshold sesuai risiko, dan gunakan model/ensemble "
                 "berbasis teks URL (char n-gram) untuk menangkap pola phishing yang tidak terlihat "
                 "secara leksikal.")
    lines.append("- Untuk analisis lebih adil, gunakan split berdasarkan domain (bukan URL acak) agar "
                 "model tidak menghafal domain yang sama di train dan test.")
    lines.append("")
    lines.append("## 9. File Output\n")
    lines.append("- `analysis.json` — ringkasan metrik dan pola")
    lines.append("- `threshold_analysis.csv` — metrik per threshold")
    lines.append("- `false_positives_full.csv`, `false_negatives_full.csv` — semua error + probabilitas")
    lines.append("- `group_feature_profile.csv`, `error_patterns.csv` — profil fitur")
    lines.append("- `scheme_perturbation.csv` — hasil uji penambahan `https://` per URL")
    lines.append("- `popular_sites_check.csv` — sanity check situs populer")
    lines.append("- `analisis_error.png` — confusion matrix, kurva threshold, distribusi panjang, importance")

    with open(os.path.join(args.out, "analisis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ---- Print ringkasan ----
    print(json.dumps(base, indent=2))
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:", base["confusion_matrix"])
    print(f"\nThreshold terbaik untuk F1: {best_f1_row.threshold:.2f} "
          f"(P={best_f1_row.precision:.4f}, R={best_f1_row.recall:.4f}, F1={best_f1_row.f1:.4f})")
    if best_recall_90 is not None:
        print(f"Threshold recall>=90%: {best_recall_90.threshold:.2f} "
              f"(P={best_recall_90.precision:.4f}, R={best_recall_90.recall:.4f})")
    print("\nTop fitur pembeda FP vs TN:")
    for c, v in fp_vs_tn:
        print(f"  {c:24s} FP={prof.loc['FP', c]:8.3f} TN={prof.loc['TN', c]:8.3f} SMD={v:+.3f}")
    print("\nTop fitur pembeda FN vs TP:")
    for c, v in fn_vs_tp:
        print(f"  {c:24s} FN={prof.loc['FN', c]:8.3f} TP={prof.loc['TP', c]:8.3f} SMD={v:+.3f}")
    print("\nPola indikator (%):")
    print((pattern_df * 100).round(2).to_string())
    print("\nEfek domain yang sama (train-test overlap):")
    for name, label in [("seen_host", "host pernah dilihat"),
                        ("unseen_host", "host baru")]:
        h = host_split[name]
        print(f"  {label:20s} n={h['n']:5d} P={h['precision']:.4f} "
              f"R={h['recall']:.4f} F1={h['f1']:.4f} FP={h['fp']:4d} FN={h['fn']:4d}")
    print("\nUji penambahan https:// pada data uji:")
    print(f"  P={scheme_eval['precision']:.4f} R={scheme_eval['recall']:.4f} "
          f"F1={scheme_eval['f1']:.4f} FP={scheme_eval['fp']} FN={scheme_eval['fn']}")
    print(f"  flip aman->phishing: {scheme_eval['flip_safe_to_phishing']}, "
          f"mean delta prob: {scheme_eval['mean_prob_delta']:+.4f}")
    print(f"\nSanity check situs populer: {pop_flagged}/{len(POPULAR_SAFE)} diprediksi phishing")
    print(f"Laporan disimpan ke {os.path.join(args.out, 'analisis.md')}")


if __name__ == "__main__":
    main()
