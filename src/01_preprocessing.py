"""
==============================================================
01_preprocessing.py
Proyek UAS: Prediksi Performa Akademik Mahasiswa
Tahap: Eksplorasi Data & Preprocessing
==============================================================
Langkah:
1. Load dataset
2. Eksplorasi data dasar (info, describe, missing value)
3. Visualisasi distribusi data & korelasi antar fitur
4. Standardisasi fitur
5. Train-test split (80:20)

Output:
- outputs/eda_distribusi.png
- outputs/eda_korelasi.png
- models/scaler.pkl
- data/train.csv, data/test.csv (fitur sudah distandardisasi + kolom asli)
==============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ------------------------------------------------------------
# 0. Konfigurasi path
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_performance.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["weekly_self_study_hours", "attendance_percentage", "class_participation"]
TARGET = "total_score"

# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------
print("=" * 60)
print("1. LOAD DATASET")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Jumlah baris  : {df.shape[0]:,}")
print(f"Jumlah kolom  : {df.shape[1]}")
print(f"Kolom         : {list(df.columns)}")

# ------------------------------------------------------------
# 2. Eksplorasi data dasar
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("2. EKSPLORASI DATA DASAR")
print("=" * 60)

print("\n--- df.info() ---")
df.info()

print("\n--- df.describe() ---")
print(df[FEATURES + [TARGET]].describe())

print("\n--- Cek missing value ---")
print(df.isnull().sum())

if "grade" in df.columns:
    print("\n--- Distribusi kolom 'grade' (jika tersedia) ---")
    print(df["grade"].value_counts())

# Hapus duplikat jika ada
n_dup = df.duplicated().sum()
print(f"\nJumlah baris duplikat: {n_dup}")
if n_dup > 0:
    df = df.drop_duplicates()
    print(f"Duplikat dihapus. Jumlah baris sekarang: {df.shape[0]:,}")

# ------------------------------------------------------------
# 3. Visualisasi distribusi data
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("3. VISUALISASI DISTRIBUSI DATA")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
cols_to_plot = FEATURES + [TARGET]
for ax, col in zip(axes.flatten(), cols_to_plot):
    sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribusi {col}")
plt.tight_layout()
dist_path = os.path.join(OUTPUT_DIR, "eda_distribusi.png")
plt.savefig(dist_path, dpi=150)
plt.close()
print(f"Grafik distribusi disimpan di: {dist_path}")

# ------------------------------------------------------------
# 4. Visualisasi korelasi antar fitur
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("4. VISUALISASI KORELASI ANTAR FITUR")
print("=" * 60)

corr = df[FEATURES + [TARGET]].corr()
print(corr)

plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Matriks Korelasi Antar Fitur")
plt.tight_layout()
corr_path = os.path.join(OUTPUT_DIR, "eda_korelasi.png")
plt.savefig(corr_path, dpi=150)
plt.close()
print(f"Heatmap korelasi disimpan di: {corr_path}")

# ------------------------------------------------------------
# 5. Standardisasi fitur
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("5. STANDARDISASI FITUR (StandardScaler)")
print("=" * 60)

X = df[FEATURES].copy()
y = df[TARGET].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=[f"{c}_scaled" for c in FEATURES])

print("Rata-rata & std sebelum scaling:")
print(X.agg(["mean", "std"]))
print("\nRata-rata & std sesudah scaling (harus ~0 dan ~1):")
print(X_scaled.agg(["mean", "std"]))

# Simpan scaler untuk dipakai ulang saat inference (mis. di aplikasi Streamlit)
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)
print(f"\nScaler disimpan di: {scaler_path}")

# ------------------------------------------------------------
# 6. Train-test split (80:20)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("6. TRAIN-TEST SPLIT (80:20)")
print("=" * 60)

# Gabungkan fitur asli + fitur scaled + target agar file train/test lengkap
full = pd.concat([X.reset_index(drop=True),
                   X_scaled.reset_index(drop=True),
                   y.reset_index(drop=True)], axis=1)

train_df, test_df = train_test_split(full, test_size=0.2, random_state=42)

print(f"Jumlah data latih (train) : {train_df.shape[0]:,} baris ({len(train_df)/len(full):.0%})")
print(f"Jumlah data uji   (test)  : {test_df.shape[0]:,} baris ({len(test_df)/len(full):.0%})")

train_path = os.path.join(BASE_DIR, "data", "train.csv")
test_path = os.path.join(BASE_DIR, "data", "test.csv")
train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
print(f"\nData latih disimpan di : {train_path}")
print(f"Data uji disimpan di   : {test_path}")

print("\nSelesai! Preprocessing berhasil dijalankan.")
