"""
==============================================================
03_evaluate_models.py
Proyek UAS: Prediksi Performa Akademik Mahasiswa
Tahap: Evaluasi & Perbandingan Model

Langkah:
1. Hitung MAE, MSE, RMSE, R^2 untuk setiap model pada data uji
2. K-Fold Cross Validation (k=5) untuk setiap model
3. Visualisasi perbandingan performa (grafik batang)
4. Cetak ringkasan hasil (untuk bagian artikel)

Output:
- outputs/perbandingan_metrik.png
- outputs/perbandingan_cv.png
- outputs/hasil_evaluasi.csv
==============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

# ------------------------------------------------------------
# 0. Konfigurasi path
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "total_score"
RANDOM_STATE = 42

with open(os.path.join(MODEL_DIR, "feature_columns.json")) as f:
    FEATURE_COLS = json.load(f)

# ------------------------------------------------------------
# 1. Load data & model
# ------------------------------------------------------------
print("=" * 60)
print("1. LOAD DATA UJI & MODEL")
print("=" * 60)

train_df = pd.read_csv(os.path.join(BASE_DIR, "data", "train.csv"))
test_df = pd.read_csv(os.path.join(BASE_DIR, "data", "test.csv"))

X_train_full = train_df[FEATURE_COLS].values
y_train_full = train_df[TARGET].values
X_test = test_df[FEATURE_COLS].values
y_test = test_df[TARGET].values

models = {
    "Linear Regression": joblib.load(os.path.join(MODEL_DIR, "model_linear_regression.pkl")),
    "Random Forest": joblib.load(os.path.join(MODEL_DIR, "model_random_forest.pkl")),
    "SVR": joblib.load(os.path.join(MODEL_DIR, "model_svr.pkl")),
}
print(f"Model dimuat: {list(models.keys())}")
print(f"Jumlah data uji: {len(X_test):,} baris")

# ------------------------------------------------------------
# 2. Evaluasi pada data uji: MAE, MSE, RMSE, R2
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("2. EVALUASI PADA DATA UJI")
print("=" * 60)

results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2
    })
    print(f"\n{name}:")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R2   : {r2:.4f}")

results_df = pd.DataFrame(results)

# ------------------------------------------------------------
# 3. K-Fold Cross Validation (k=5)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("3. K-FOLD CROSS VALIDATION (k=5)")
print("=" * 60)
print("""
Catatan: Cross-validation dijalankan pada SUBSAMPLE data latih
(5.000 baris, diambil acak) agar waktu komputasi tetap wajar --
terutama karena SVR memiliki kompleksitas komputasi tinggi (O(n^2)-O(n^3)).
Ukuran subsample ini konsisten dengan strategi subsampling yang
dipakai saat GridSearchCV dan pelatihan model SVR pada tahap sebelumnya.
""")

rng = np.random.default_rng(RANDOM_STATE)
cv_sample_size = min(5000, len(X_train_full))
cv_idx = rng.choice(len(X_train_full), size=cv_sample_size, replace=False)
X_cv, y_cv = X_train_full[cv_idx], y_train_full[cv_idx]

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_summary = []
for name, model in models.items():
    scores_r2 = cross_val_score(model, X_cv, y_cv, cv=kf, scoring="r2", n_jobs=1)
    scores_neg_mse = cross_val_score(model, X_cv, y_cv, cv=kf, scoring="neg_mean_squared_error", n_jobs=1)
    rmse_scores = np.sqrt(-scores_neg_mse)

    cv_summary.append({
        "Model": name,
        "R2_mean": scores_r2.mean(), "R2_std": scores_r2.std(),
        "RMSE_mean": rmse_scores.mean(), "RMSE_std": rmse_scores.std(),
    })
    print(f"\n{name}:")
    print(f"  R2 tiap fold   : {np.round(scores_r2, 4)}")
    print(f"  R2 rata-rata   : {scores_r2.mean():.4f} (+/- {scores_r2.std():.4f})")
    print(f"  RMSE rata-rata : {rmse_scores.mean():.4f} (+/- {rmse_scores.std():.4f})")

cv_df = pd.DataFrame(cv_summary)

# ------------------------------------------------------------
# 4. Visualisasi perbandingan performa model
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("4. VISUALISASI PERBANDINGAN MODEL")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

metrics_to_plot = ["MAE", "MSE", "RMSE", "R2"]
colors = ["#4C72B0", "#DD8452", "#55A868"]
for ax, metric in zip(axes.flatten(), metrics_to_plot):
    bars = ax.bar(results_df["Model"], results_df[metric], color=colors)
    ax.set_title(f"Perbandingan {metric}")
    ax.set_ylabel(metric)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9)
plt.tight_layout()
metric_path = os.path.join(OUTPUT_DIR, "perbandingan_metrik.png")
plt.savefig(metric_path, dpi=150)
plt.close()
print(f"Grafik perbandingan metrik disimpan di: {metric_path}")

# Grafik cross-validation (R2 dan RMSE rata-rata dengan error bar)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(cv_df["Model"], cv_df["R2_mean"], yerr=cv_df["R2_std"], capsize=6, color=colors)
axes[0].set_title("R2 rata-rata (5-Fold CV)")
axes[0].set_ylabel("R2")

axes[1].bar(cv_df["Model"], cv_df["RMSE_mean"], yerr=cv_df["RMSE_std"], capsize=6, color=colors)
axes[1].set_title("RMSE rata-rata (5-Fold CV)")
axes[1].set_ylabel("RMSE")
plt.tight_layout()
cv_path = os.path.join(OUTPUT_DIR, "perbandingan_cv.png")
plt.savefig(cv_path, dpi=150)
plt.close()
print(f"Grafik perbandingan CV disimpan di: {cv_path}")

# ------------------------------------------------------------
# 5. Simpan tabel hasil
# ------------------------------------------------------------
final_table = results_df.merge(cv_df, on="Model")
csv_path = os.path.join(OUTPUT_DIR, "hasil_evaluasi.csv")
final_table.to_csv(csv_path, index=False)
print(f"\nTabel hasil evaluasi lengkap disimpan di: {csv_path}")
print("\n" + final_table.to_string(index=False))

print("\nSelesai! Evaluasi model berhasil dijalankan.")
