# Analisis Model Deteksi Phishing URL

Model: **RandomForestClassifier** | Threshold: **0.5** | Data uji: **20,000 URL** (4,483 phishing, 15,517 aman)

## 1. Metrik Utama

| Metrik | Nilai |
|---|---:|
| Precision | 0.8703 (87.03%) |
| Recall / Sensitivity | 0.7018 (70.18%) |
| F1-score | 0.7770 (77.70%) |
| Accuracy | 0.9097 (90.97%) |
| Specificity | 0.9698 (96.98%) |
| Balanced accuracy | 0.8358 (83.58%) |
| Matthews Correlation Coefficient | 0.7277 (72.77%) |
| ROC-AUC | 0.9444 (94.44%) |
| PR-AUC | 0.8802 (88.02%) |
| False Positive Rate | 0.0302 (3.02%) |
| False Negative Rate | 0.2982 (29.82%) |

Confusion matrix (baris = aktual, kolom = prediksi):

- True Negative (aman → aman): **15,048**
- False Positive (aman → phishing): **469**
- False Negative (phishing → aman): **1,337**
- True Positive (phishing → phishing): **3,146**

> Catatan teknis: ada **24** URL dengan probabilitas tepat 0,5 (11 aman, 13 phishing). `train.py` memakai `model.predict()` (argmax) sehingga kasus ini masuk kelas **aman**, sedangkan `app.py`/`predict.py` memakai `p >= 0.5` sehingga masuk **phishing**. Dengan aturan app.py, confusion matrix menjadi TN=15,037, FP=480, FN=1,324, TP=3,159.

## 2. Analisis Threshold

- Threshold 0.50 → precision 0.870, recall 0.702, F1 0.777
- Threshold dengan F1 terbaik: **0.40** (precision 0.808, recall 0.764, F1 0.786)
- Untuk recall ≥ 90%: threshold **0.15** (precision 0.577, recall 0.913, F1 0.707)

## 3. False Positive (URL aman diprediksi phishing)

Jumlah: **469** dari 15,517 URL aman (FPR = **3.02%**).

Rata-rata fitur pembeda FP vs TN (SMD = standardized mean difference):

| Fitur | Rata-rata FP | Rata-rata TN | SMD |
|---|---:|---:|---:|
| suspicious_word_count | 0.190 | 0.020 | +0.550 |
| num_hyphens | 0.343 | 1.358 | -0.505 |
| host_entropy | 3.436 | 3.304 | +0.398 |
| num_dots | 2.203 | 1.778 | +0.393 |
| path_length | 19.674 | 26.983 | -0.344 |
| host_length | 17.806 | 15.789 | +0.335 |

- Kata mencurigakan yang muncul di FP: {'free': 41, 'bank': 26, 'account': 8, 'ebay': 7, 'login': 3, 'update': 3, 'confirm': 1}
- TLD terbanyak: {'.com': 309, '.org': 40, '.net': 32, '.edu': 18, '.uk': 18, '.ca': 11, '.au': 7, '.info': 5}
- Host yang paling sering: {'myspace.com': 3, '9rank.com': 3, 'facebook.com': 3, 'twitter.com': 2, 'mylife.com': 2, 'www.thefreecountry.com': 2, 'groups.google.com': 2, 'ckuik.com': 2}

Contoh FP dengan skor phishing tertinggi:

- `wiserearth.org/resource/view/37f0020466a20c80488dbdff96eaee8e` — skor 0.980
- `suite101.com/baseball` — skor 0.960
- `twitcam.livestream.com/7cjlo` — skor 0.935
- `server9.myebiz.com/ublogin/ubuilder.jsp` — skor 0.930
- `elliekemper.2p.net/` — skor 0.926
- `articles.moneycentral.msn.com/Banking/BetterBanking/DeclineMyDebitCardPlease.aspx` — skor 0.920
- `therealtechn9ne.ning.com/video` — skor 0.920
- `mail.wlio.com/webmail/Login.aspx?NoLogin=true` — skor 0.905
- `twitter.com/firmendb` — skor 0.905
- `china923fm.com/directions` — skor 0.905

## 4. False Negative (URL phishing diprediksi aman)

Jumlah: **1,337** dari 4,483 URL phishing (FNR = **29.82%**).

Rata-rata fitur pembeda FN vs TP (SMD):

| Fitur | Rata-rata FN | Rata-rata TP | SMD |
|---|---:|---:|---:|
| suspicious_word_count | 0.016 | 0.704 | -0.942 |
| digit_ratio | 0.035 | 0.135 | -0.816 |
| entropy | 4.024 | 4.355 | -0.725 |
| url_length | 40.078 | 83.694 | -0.720 |
| num_digits | 1.698 | 14.002 | -0.710 |
| num_special | 5.681 | 10.482 | -0.654 |

- Kata mencurigakan yang muncul di FN: {'login': 6, 'update': 3, 'bank': 3, 'paypal': 3, 'free': 2, 'ebay': 2, 'secure': 1, 'account': 1}
- TLD terbanyak: {'.com': 625, '.net': 71, '.br': 62, '.ru': 52, '.org': 49, '.info': 34, '.pl': 26, '.au': 25}
- Host yang paling sering: {'veganvet.net': 4, 'twitter.com': 3, 'home.comcast.net': 3, 'www.terminaldemanizales.com': 3, 'oocities.org': 2, 'eap-tracker.egenerator.se': 2, 'yug-tur.ru': 2, 'birthstory.com': 2}

Contoh FN dengan skor phishing terendah:

- `milliner.ca/lpaeibpto` — skor 0.000
- `zenergytrainingforlife.com/` — skor 0.000
- `tlvegan.com/` — skor 0.000
- `bestairlinepricetags.com/` — skor 0.000
- `webprovinet.ekiwi.es/` — skor 0.000
- `dailypoliticsnews.com/` — skor 0.000
- `nomoredeadbatteries.org/` — skor 0.000
- `pandasmedia.info/` — skor 0.000
- `alraysa.com/` — skor 0.000
- `defenceiq.us/` — skor 0.000

## 5. Pola Indikator per Kelompok

Nilai dalam persen (%):

| indikator                 |    TP |    TN |    FP |    FN |
|:--------------------------|------:|------:|------:|------:|
| punya kata mencurigakan   | 42.43 |  1.98 | 18.12 |  1.57 |
| pakai HTTPS               |  0    |  0    |  0    |  0    |
| TLD berisiko              |  2.67 |  0    |  0    |  0    |
| URL shortener             |  4.45 |  6.57 |  4.69 |  5.01 |
| host berupa IP            |  4.48 |  0.01 |  0    |  0    |
| ada '@' di URL            |  1.88 |  0.07 |  0.21 |  0.07 |
| >= 2 subdomain            | 18.44 |  3.93 | 10.23 |  5.68 |
| path/query panjang (>40)  | 47.68 | 24.08 | 18.34 | 12.94 |
| banyak tanda hubung (>=3) |  8.11 | 18.29 |  2.99 |  3.29 |
| banyak digit (>=10)       | 35.35 |  9.12 |  8.32 |  4.19 |

10 fitur paling penting (Random Forest):

| Fitur | Importance |
|---|---:|
| entropy | 0.1120 |
| host_entropy | 0.1017 |
| suspicious_word_count | 0.0981 |
| path_length | 0.0959 |
| url_length | 0.0861 |
| num_digits | 0.0760 |
| num_special | 0.0706 |
| num_dots | 0.0704 |
| host_length | 0.0689 |
| digit_ratio | 0.0581 |

## 6. Efek Domain yang Sama (Train–Test Overlap)

Split acak per URL membuat **54.63%** URL uji memiliki host yang juga muncul di data latih. Model jadi lebih mudah mengenali domain yang sudah pernah dilihat:

| Kelompok | n | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Host pernah dilihat (train) | 10,926 | 0.891 | 0.826 | 0.857 | 155 | 268 |
| Host benar-benar baru | 9,074 | 0.857 | 0.637 | 0.731 | 314 | 1,069 |

Recall pada host baru hanya **63.7%**, jauh di bawah host yang sudah dilihat (**82.6%**). Artinya sebagian performa model berasal dari hafalan domain, bukan generalisasi pola phishing.

## 7. Uji Operasional: Format URL dan Situs Populer

Data latih hampir seluruhnya berupa URL **tanpa skema** (1 dari 100,000 URL memakai `https`). Padahal pengguna app biasanya mengetik `https://...`.

| Skenario | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| URL uji asli (tanpa skema) | 0.870 | 0.702 | 0.777 | 469 | 1,337 |
| URL uji + `https://` | 0.594 | 0.684 | 0.636 | 2,097 | 1,415 |

Menambahkan `https://` membuat **2,174** URL aman berubah menjadi phishing dan menaikkan FP dari **469** menjadi **2,097**. Precision jatuh dari **0.870** ke **0.594**. Ini adalah masalah out-of-distribution yang paling berdampak pada pemakaian nyata.

Uji sanity check pada **30 situs populer** yang jelas aman: **30/30** diprediksi phishing. Contoh:

| URL | Skor phishing |
|---|---:|
| `https://github.com` | 0.891 |
| `https://openai.com` | 0.875 |
| `https://www.instagram.com` | 0.870 |
| `https://stackoverflow.com` | 0.863 |
| `https://www.netflix.com` | 0.857 |
| `https://www.nytimes.com` | 0.847 |
| `https://www.linkedin.com` | 0.847 |
| `https://www.dropbox.com` | 0.838 |
| `https://twitter.com` | 0.834 |
| `https://www.apple.com` | 0.833 |

Model juga sangat sensitif terhadap perubahan kecil: `google.com` diberi skor 1,000, tetapi `google.com/` diberi skor 0,000. Ini menunjukkan pohon keputusan menghafal kombinasi fitur pada data latih, bukan memahami reputasi domain.

## 8. Interpretasi dan Rekomendasi

- Recall lebih rendah dari precision berarti model cenderung **melewatkan phishing** (FN tinggi). Ini berbahaya untuk keamanan karena URL berbahaya lolos sebagai aman.
- Fitur `has_https` hampir konstan pada dataset ini (URL umumnya ditulis tanpa skema), sehingga kontribusinya nyaris nol. Ini bukan informasi bahwa HTTPS tidak penting, melainkan bahwa fitur tersebut belum diekstrak dengan benar dari data.
- Precision yang tinggi berarti alarm palsu relatif terkendali, tetapi FP tetap membebani pengguna/analis (alert fatigue).
- Banyak FN adalah URL phishing yang secara leksikal 'bersih': pendek, tanpa kata kunci sensitif, digit/simbol sedikit, dan domain terlihat wajar. Model memberi skor 0,000 pada beberapa contoh, sehingga ada kemungkinan URL tersebut sudah mati, di-hosting di domain sah/terkompromi, atau merupakan label noise. Perlu verifikasi manual sebelum dipakai sebagai dasar perbaikan.
- FP didominasi URL sah yang memuat kata sensitif di path/subdomain (mis. free, bank, account, login), punya lebih banyak subdomain/titik, dan host entropy lebih tinggi. Model menganggapnya mirip pola phishing.
- `TLD berisiko` hanya muncul pada TP (2,67%) dan `host berupa IP` juga nyaris hanya pada TP (4,48%). Keduanya membantu precision, tetapi tidak membantu recall karena mayoritas phishing tidak memakai pola tersebut.
- `URL shortener` muncul di TN (6,57%), FN (5,01%), dan FP (4,69%) dengan proporsi mirip, jadi fitur ini bukan pembeda kuat pada dataset ini.
- `num_hyphens` justru lebih tinggi pada TN (18,29% punya ≥3 tanda hubung) daripada TP (8,11%). Fitur ini bisa menyesatkan dan tidak cocok dipakai sendirian.
- Rekomendasi: tambahkan fitur host-based/reputasi (umur domain, WHOIS, TLS, kesamaan merek), kalibrasi threshold sesuai risiko, dan gunakan model/ensemble berbasis teks URL (char n-gram) untuk menangkap pola phishing yang tidak terlihat secara leksikal.
- Untuk analisis lebih adil, gunakan split berdasarkan domain (bukan URL acak) agar model tidak menghafal domain yang sama di train dan test.

## 9. File Output

- `analysis.json` — ringkasan metrik dan pola
- `threshold_analysis.csv` — metrik per threshold
- `false_positives_full.csv`, `false_negatives_full.csv` — semua error + probabilitas
- `group_feature_profile.csv`, `error_patterns.csv` — profil fitur
- `scheme_perturbation.csv` — hasil uji penambahan `https://` per URL
- `popular_sites_check.csv` — sanity check situs populer
- `analisis_error.png` — confusion matrix, kurva threshold, distribusi panjang, importance