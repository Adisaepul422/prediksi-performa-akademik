"""
==============================================================
02_train_models.py
Proyek UAS: Prediksi Performa Akademik Mahasiswa
Tahap: Pelatihan & Perbandingan Model

Model yang dilatih:
1. Linear Regression   -> baseline (model paling sederhana)
2. Random Forest Reg.  -> model ensemble, tuning dgn GridSearchCV
3. Support Vector Reg. -> model kernel-based (RBF)

Catatan penting:
- Dataset berjumlah ~1.000.000 baris. SVR memiliki kompleksitas
  komputasi O(n^2) - O(n^3) sehingga TIDAK feasible dilatih pada
  800.000 baris data latih penuh (bisa memakan waktu berjam-jam).
  Oleh karena itu, mengikuti praktik umum, SVR dilatih pada
  SUBSAMPLE acak (default 15.000 baris) dari data latih.
  Hal ini didokumentasikan sebagai batasan metodologis di artikel.
- Linear Regression & Random Forest tetap dilatih pada seluruh
  data latih (800.000 baris) karena kompleksitasnya jauh lebih
  ringan.

Output:
- models/model_linear_regression.pkl
- models/model_random_forest.pkl
- models/model_svr.pkl
- models/feature_columns.json
==============================================================
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import time

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

# ------------------------------------------------------------
# 0. Konfigurasi path
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Gunakan fitur yang SUDAH DISTANDARDISASI hasil preprocessing
FEATURE_COLS = [
    "weekly_self_study_hours_scaled",
    "attendance_percentage_scaled",
    "class_participation_scaled",
]
TARGET = "total_score"
SVR_SUBSAMPLE_SIZE = 4000    # ukuran subsample khusus untuk SVR
RANDOM_STATE = 42

# ------------------------------------------------------------
# 1. Load data hasil preprocessing
# ------------------------------------------------------------
print("=" * 60)
print("1. LOAD DATA TRAIN")
print("=" * 60)
train_df = pd.read_csv(os.path.join(BASE_DIR, "data", "train.csv"))
X_train = train_df[FEATURE_COLS].values
y_train = train_df[TARGET].values
print(f"Jumlah data latih: {X_train.shape[0]:,} baris, {X_train.shape[1]} fitur")

with open(os.path.join(MODEL_DIR, "feature_columns.json"), "w") as f:
    json.dump(FEATURE_COLS, f)

# ------------------------------------------------------------
# 2. MODEL 1: Linear Regression (baseline)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("2. LINEAR REGRESSION (BASELINE)")
print("=" * 60)
print("""
Alasan pemilihan:
Linear Regression digunakan sebagai baseline karena kesederhanaan
dan interpretabilitasnya. Model ini mengasumsikan hubungan linear
antara fitur (jam belajar mandiri, kehadiran, partisipasi kelas)
dan skor akhir mahasiswa. Digunakan sebagai pembanding untuk melihat
seberapa besar peningkatan performa yang diberikan oleh model yang
lebih kompleks (Random Forest, SVR).
""")

t0 = time.time()
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
print(f"Waktu pelatihan: {time.time() - t0:.2f} detik")

print("Koefisien model (arsitektur Linear Regression):")
for fname, coef in zip(FEATURE_COLS, lr_model.coef_):
    print(f"  {fname:35s} : {coef:.4f}")
print(f"  Intercept                          : {lr_model.intercept_:.4f}")

joblib.dump(lr_model, os.path.join(MODEL_DIR, "model_linear_regression.pkl"))

# ------------------------------------------------------------
# 3. MODEL 2: Random Forest Regressor + GridSearchCV
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("3. RANDOM FOREST REGRESSOR (+ GridSearchCV)")
print("=" * 60)
print("""
Alasan pemilihan:
Random Forest dipilih karena mampu menangkap hubungan non-linear
dan interaksi antar fitur tanpa perlu asumsi distribusi data yang
ketat. Sebagai model ensemble berbasis banyak decision tree, Random
Forest umumnya lebih tahan terhadap overfitting dibanding satu
decision tree tunggal, serta memberikan estimasi feature importance
yang berguna untuk interpretasi.
""")

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 5],
}

# Grid search dijalankan pada subsample agar waktu komputasi wajar,
# lalu model FINAL dilatih ulang pada seluruh data latih dengan
# parameter terbaik yang ditemukan.
# Catatan: ukuran subsample & jumlah pohon bisa diperbesar jika
# komputer Anda memiliki lebih banyak core / RAM.
rng = np.random.default_rng(RANDOM_STATE)
GS_SAMPLE_SIZE = 4000        # subsample untuk GridSearchCV (ringan utk komputer standar)
FINAL_TRAIN_SAMPLE = 60000   # subsample utk pelatihan model final (bisa diganti len(X_train) jika komputer kuat)

gs_idx = rng.choice(len(X_train), size=min(GS_SAMPLE_SIZE, len(X_train)), replace=False)
X_gs, y_gs = X_train[gs_idx], y_train[gs_idx]

print(f"GridSearchCV dijalankan pada subsample {len(X_gs):,} baris (cv=3)...")
t0 = time.time()
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    param_grid=param_grid,
    cv=2,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_gs, y_gs)
print(f"Waktu GridSearchCV: {time.time() - t0:.2f} detik")
print(f"Parameter terbaik : {grid_search.best_params_}")

best_params = grid_search.best_params_
final_idx = rng.choice(len(X_train), size=min(FINAL_TRAIN_SAMPLE, len(X_train)), replace=False)
X_final, y_final = X_train[final_idx], y_train[final_idx]
print(f"\nMelatih model Random Forest FINAL pada subsample data latih "
      f"({len(X_final):,} dari {len(X_train):,} baris) dengan parameter terbaik...")
t0 = time.time()
rf_model = RandomForestRegressor(
    **best_params, random_state=RANDOM_STATE, n_jobs=-1
)
rf_model.fit(X_final, y_final)
print(f"Waktu pelatihan model final: {time.time() - t0:.2f} detik")

print("\nArsitektur / parameter Random Forest final:")
for k, v in rf_model.get_params().items():
    if k in ["n_estimators", "max_depth", "min_samples_leaf",
              "min_samples_split", "max_features", "random_state"]:
        print(f"  {k:20s} : {v}")

print("\nFeature importance:")
for fname, imp in zip(FEATURE_COLS, rf_model.feature_importances_):
    print(f"  {fname:35s} : {imp:.4f}")

joblib.dump(rf_model, os.path.join(MODEL_DIR, "model_random_forest.pkl"))

# ------------------------------------------------------------
# 4. MODEL 3: Support Vector Regressor (SVR)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("4. SUPPORT VECTOR REGRESSOR (SVR)")
print("=" * 60)
print("""
Alasan pemilihan:
SVR dipilih untuk melihat performa pendekatan berbasis kernel (RBF)
yang mampu memodelkan hubungan non-linear dengan margin toleransi
error (epsilon-insensitive loss). SVR sering digunakan sebagai
pembanding terhadap model ensemble seperti Random Forest untuk
mengevaluasi apakah pendekatan berbasis kernel lebih unggul pada
data dengan skala fitur yang sudah distandardisasi.

Catatan: karena kompleksitas komputasi SVR yang tinggi (O(n^2)-O(n^3)),
model dilatih pada subsample acak sebanyak {} baris dari data latih,
bukan pada keseluruhan 800.000 baris.
""".format(SVR_SUBSAMPLE_SIZE))

svr_idx = rng.choice(len(X_train), size=min(SVR_SUBSAMPLE_SIZE, len(X_train)), replace=False)
X_svr, y_svr = X_train[svr_idx], y_train[svr_idx]

t0 = time.time()
svr_model = SVR(kernel="rbf", C=10, epsilon=0.5, gamma="scale")
svr_model.fit(X_svr, y_svr)
print(f"Waktu pelatihan: {time.time() - t0:.2f} detik (subsample {len(X_svr):,} baris)")

print("Parameter SVR:")
for k, v in svr_model.get_params().items():
    if k in ["kernel", "C", "epsilon", "gamma"]:
        print(f"  {k:10s} : {v}")

joblib.dump(svr_model, os.path.join(MODEL_DIR, "model_svr.pkl"))

# Simpan info subsample index agar evaluasi CV konsisten (opsional)
joblib.dump({"svr_subsample_idx": svr_idx}, os.path.join(MODEL_DIR, "svr_meta.pkl"))

print("\n" + "=" * 60)
print("SEMUA MODEL BERHASIL DILATIH DAN DISIMPAN DI FOLDER 'models/'")
print("=" * 60)
