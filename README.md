# Prediksi Performa Akademik Mahasiswa — Proyek UAS Kecerdasan Buatan

Proyek ini memprediksi `total_score` (skor akademik) mahasiswa
berdasarkan tiga fitur: `weekly_self_study_hours`,
`attendance_percentage`, dan `class_participation`, menggunakan
dataset dari Kaggle ("Student Performance Dataset").

## 📁 Struktur Folder

```
project/
├── data/
│   ├── student_performance.csv     # dataset asli (1.000.000 baris)
│   ├── train.csv                   # dibuat otomatis oleh 01_preprocessing.py
│   └── test.csv                    # dibuat otomatis oleh 01_preprocessing.py
├── src/
│   ├── 01_preprocessing.py         # eksplorasi data, visualisasi, scaling, split
│   ├── 02_train_models.py          # training Linear Reg, Random Forest, SVR
│   ├── 03_evaluate_models.py       # evaluasi metrik + cross-validation
│   └── 04_testing.py               # pengujian model & fungsionalitas aplikasi
├── app/
│   ├── app.py                      # aplikasi Streamlit
│   └── requirements.txt            # dependensi aplikasi
├── models/                         # dibuat otomatis (scaler & model .pkl)
├── outputs/                        # dibuat otomatis (grafik, tabel hasil, CSV)
└── docs/
    ├── 01_deskripsi_dataset.md     # untuk bagian artikel: deskripsi dataset
    ├── 02_metodologi.md            # untuk bagian artikel: metodologi & alasan pemilihan model
    └── 03_hasil_evaluasi.md        # untuk bagian artikel: analisis hasil evaluasi
```

## ▶️ Cara Menjalankan (Urutan Wajib)

Buka folder `project/` di VS Code, lalu jalankan lewat terminal
(pastikan sudah `pip install` semua library yang dibutuhkan — lihat
bagian **Instalasi** di bawah):

```bash
# 1. Preprocessing (wajib dijalankan pertama kali)
python src/01_preprocessing.py

# 2. Melatih 3 model (Linear Regression, Random Forest, SVR)
python src/02_train_models.py

# 3. Evaluasi & perbandingan model
python src/03_evaluate_models.py

# 4. Pengujian model & fungsionalitas aplikasi
python src/04_testing.py

# 5. Menjalankan aplikasi web
streamlit run app/app.py
```

Setiap script akan otomatis membuat file-file yang dibutuhkan script
berikutnya (`train.csv`/`test.csv`, model `.pkl`, `scaler.pkl`, dan
file-file di folder `outputs/`), jadi urutan di atas **harus diikuti**.

## 📦 Instalasi

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit tabulate
```

Atau khusus untuk menjalankan aplikasi Streamlit saja:

```bash
pip install -r app/requirements.txt
```

## ⚙️ Catatan Performa Komputasi

Dataset ini berukuran besar (1.000.000 baris). Untuk menjaga waktu
komputasi tetap wajar di komputer standar, `02_train_models.py` dan
`03_evaluate_models.py` menggunakan **subsampling acak** pada tahap
GridSearchCV, pelatihan SVR, dan cross-validation (detail & alasannya
dijelaskan di `docs/02_metodologi.md`). Evaluasi akhir tetap dilakukan
pada seluruh 200.000 baris data uji. Jika komputer Anda cukup kuat
(banyak core CPU/RAM besar), Anda bisa memperbesar ukuran subsample
pada variabel `GS_SAMPLE_SIZE`, `FINAL_TRAIN_SAMPLE`, `SVR_SUBSAMPLE_SIZE`
(di `02_train_models.py`) dan `cv_sample_size` (di `03_evaluate_models.py`).

## 📊 Ringkasan Hasil (dari eksekusi contoh)

| Model | R² (test) | RMSE (test) |
|---|---|---|
| Linear Regression | 0,660 | 8,996 |
| **Random Forest (terbaik)** | **0,715** | **8,236** |
| SVR | 0,706 | 8,362 |

Detail analisis lengkap ada di `docs/03_hasil_evaluasi.md`.
