# Detektor Phishing URL

Proyek Final Keamanan Informasi — klasifikasi URL phishing menggunakan fitur leksikal dan model machine learning.

## Struktur

| File | Keterangan |
|---|---|
| `features.py` | Ekstraksi 22 fitur leksikal dari URL |
| `train.py` | Training Logistic Regression + Random Forest, evaluasi, simpan model |
| `predict.py` | Prediksi lewat CLI |
| `app.py` | Demo web Streamlit |
| `analyze.py` | Analisis mendalam precision, recall, F1, FP, dan FN |
| `dataset/dataset.csv` | Dataset URL berlabel (`good` / `bad`) |
| `outputs/` | Model, metrik, confusion matrix, dan laporan analisis |

## Instalasi

```bash
python -m pip install -r requirements.txt
```

## Menjalankan

Training dan evaluasi:

```bash
python train.py --data dataset/dataset.csv
```

Model akan disimpan ke `outputs/model.joblib`. Model tidak disertakan di repository karena ukurannya melebihi batas GitHub; jalankan training untuk membuatnya.

Prediksi CLI:

```bash
python predict.py "http://contoh-url.com"
```

Demo web:

```bash
streamlit run app.py
```

Analisis lengkap:

```bash
python analyze.py --data dataset/dataset.csv
```

## Hasil Evaluasi (Random Forest, threshold 0,5)

- Precision: **0,8703**
- Recall: **0,7018**
- F1-score: **0,7770**
- Accuracy: **0,9097**
- ROC-AUC: **0,9444**
- Confusion matrix: TN 15.048, FP 469, FN 1.337, TP 3.146

Laporan lengkap ada di [`outputs/analisis.md`](outputs/analisis.md).

## Catatan Penting

- Dataset latih hampir seluruhnya berupa URL tanpa skema (`https://`). Menambahkan `https://` ke data uji menurunkan precision dari 0,870 menjadi 0,594 dan menaikkan FP dari 469 menjadi 2.097.
- Split acak per URL membuat 54,63% URL uji memiliki host yang sama dengan data latih, sehingga metrik cenderung optimistis.
- Model belum siap dipakai produksi tanpa normalisasi URL, augmentasi skema, dan fitur reputasi domain.
