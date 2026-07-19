# Metodologi — Pemilihan dan Perbandingan Algoritma

## Algoritma yang Digunakan

Penelitian ini membandingkan tiga algoritma regresi untuk memprediksi
`total_score` mahasiswa berdasarkan tiga fitur input yang telah
distandardisasi (`weekly_self_study_hours`, `attendance_percentage`,
`class_participation`):

### 1. Linear Regression (Baseline)
Linear Regression dipilih sebagai model *baseline* karena
kesederhanaan dan interpretabilitasnya yang tinggi. Model ini
mengasumsikan hubungan linear antar fitur dan target, sehingga
cocok digunakan sebagai titik acuan (*benchmark*) untuk mengukur
seberapa besar peningkatan performa yang diberikan oleh model yang
lebih kompleks. Koefisien model juga memberikan gambaran awal
mengenai arah dan kekuatan hubungan tiap fitur terhadap target.

### 2. Random Forest Regressor
Random Forest dipilih karena kemampuannya menangkap hubungan
non-linear dan interaksi antar fitur tanpa memerlukan asumsi
distribusi data yang ketat. Sebagai model ensemble berbasis banyak
*decision tree*, Random Forest umumnya lebih tahan terhadap
*overfitting* dibandingkan satu *decision tree* tunggal, serta
menyediakan estimasi *feature importance* yang berguna untuk
interpretasi hasil. Hyperparameter dioptimasi menggunakan
`GridSearchCV` dengan parameter yang diuji meliputi `n_estimators`
(100, 200), `max_depth` (10, 20, None), dan `min_samples_leaf` (1, 5).

### 3. Support Vector Regressor (SVR)
SVR dengan kernel RBF (*Radial Basis Function*) dipilih untuk
melihat performa pendekatan berbasis kernel yang mampu memodelkan
hubungan non-linear melalui *epsilon-insensitive loss*. SVR menjadi
pembanding menarik terhadap Random Forest karena mekanisme
pembelajarannya yang sangat berbeda (berbasis *margin* dan
*support vectors*, bukan berbasis *tree*), sehingga dapat memberikan
gambaran apakah pendekatan kernel lebih unggul pada data dengan
skala fitur yang sudah distandardisasi.

## Catatan Metodologis: Strategi Subsampling

Dataset yang digunakan berjumlah 1.000.000 baris (800.000 baris data
latih setelah pembagian 80:20). Ukuran ini sangat besar untuk
algoritma dengan kompleksitas komputasi tinggi seperti SVR, yang
memiliki kompleksitas waktu antara O(n²) hingga O(n³). Melatih SVR
pada 800.000 baris data secara langsung tidak *feasible* secara
komputasi pada perangkat keras umum (komputer pribadi).

Oleh karena itu, penelitian ini menerapkan strategi *subsampling*
acak (dengan *random_state* tetap agar hasil dapat direproduksi)
sebagai berikut:

- **GridSearchCV** untuk Random Forest dijalankan pada subsample
  4.000 baris data latih (bukan 800.000 baris penuh) untuk mempercepat
  proses pencarian hyperparameter.
- **Model Random Forest final** dilatih ulang menggunakan parameter
  terbaik hasil GridSearchCV pada subsample yang lebih besar (60.000
  baris) dari total 800.000 baris data latih.
- **Model SVR** dilatih pada subsample 4.000 baris data latih.
- **K-Fold Cross Validation (k=5)** untuk ketiga model dijalankan pada
  subsample 5.000 baris data latih agar waktu komputasi tetap wajar
  dan konsisten antar model yang dibandingkan.
- **Evaluasi akhir (MAE, MSE, RMSE, R²)** tetap dilakukan pada
  **seluruh data uji (200.000 baris)** yang belum pernah dilihat model
  manapun selama pelatihan, sehingga hasil evaluasi akhir tetap valid
  dan representatif.

Strategi ini merupakan praktik umum dalam penelitian *machine learning*
skala besar, di mana subsampling digunakan pada tahap tuning dan
pelatihan model yang mahal secara komputasi, namun evaluasi akhir
tetap dilakukan pada data uji yang utuh. Jika tersedia sumber daya
komputasi yang lebih besar (lebih banyak *core* CPU/RAM), ukuran
subsample pada `src/02_train_models.py` dan `src/03_evaluate_models.py`
dapat diperbesar atau dihilangkan sepenuhnya.
