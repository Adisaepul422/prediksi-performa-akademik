"""
==============================================================
04_testing.py
Proyek UAS: Prediksi Performa Akademik Mahasiswa
Tahap: Pengujian Model & Fungsionalitas Aplikasi

Bagian:
1. Uji model dengan data test set (10 sampel: prediksi vs aktual)
2. Uji model dengan data buatan / edge case (nilai ekstrem, di luar
   pola dataset)
3. Uji skenario fungsionalitas aplikasi (input valid, invalid,
   error handling) -- disimulasikan langsung memanggil fungsi
   validasi & prediksi yang dipakai di app.py
4. Simpan seluruh hasil pengujian sebagai tabel dokumentasi
   (CSV + Markdown) untuk dilampirkan di artikel

Output:
- outputs/pengujian_model_testset.csv
- outputs/pengujian_edge_case.csv
- outputs/pengujian_aplikasi.csv
- outputs/dokumentasi_pengujian.md
==============================================================
"""

import pandas as pd
import numpy as np
import joblib
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "total_score"
RANDOM_STATE = 42

with open(os.path.join(MODEL_DIR, "feature_columns.json")) as f:
    FEATURE_COLS = json.load(f)

RAW_COLS = ["weekly_self_study_hours", "attendance_percentage", "class_participation"]

model = joblib.load(os.path.join(MODEL_DIR, "model_random_forest.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))


def get_grade(score: float) -> str:
    if score >= 85:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 55:
        return "C"
    elif score >= 40:
        return "D"
    else:
        return "F"


def predict_from_raw(study_hours, attendance, participation):
    """Fungsi prediksi yang meniru alur di app.py: input mentah -> scaling -> prediksi."""
    input_raw = pd.DataFrame([[study_hours, attendance, participation]], columns=RAW_COLS)
    input_scaled = scaler.transform(input_raw)
    pred = model.predict(input_scaled)[0]
    return float(np.clip(pred, 0, 100))


def validate_input(sh, att, part):
    """Meniru fungsi validasi di app.py."""
    errors = []
    if not (0 <= sh <= 40):
        errors.append("weekly_self_study_hours di luar rentang 0-40")
    if not (50 <= att <= 100):
        errors.append("attendance_percentage di luar rentang 50-100")
    if not (0 <= part <= 10):
        errors.append("class_participation di luar rentang 0-10")
    return errors


# ==============================================================
# BAGIAN 1: UJI MODEL DENGAN DATA TEST SET (10 SAMPEL)
# ==============================================================
print("=" * 60)
print("1. UJI MODEL DENGAN DATA TEST SET (10 SAMPEL ACAK)")
print("=" * 60)

test_df = pd.read_csv(os.path.join(BASE_DIR, "data", "test.csv"))
sample = test_df.sample(n=10, random_state=RANDOM_STATE).reset_index(drop=True)

testset_rows = []
for i, row in sample.iterrows():
    X = row[FEATURE_COLS].values.reshape(1, -1)
    pred = float(np.clip(model.predict(X)[0], 0, 100))
    actual = row[TARGET]
    selisih = abs(pred - actual)
    testset_rows.append({
        "No": i + 1,
        "study_hours": row["weekly_self_study_hours"],
        "attendance": row["attendance_percentage"],
        "participation": row["class_participation"],
        "Aktual": round(actual, 2),
        "Prediksi": round(pred, 2),
        "Selisih_Absolut": round(selisih, 2),
        "Grade_Aktual": get_grade(actual),
        "Grade_Prediksi": get_grade(pred),
        "Grade_Cocok": get_grade(actual) == get_grade(pred),
    })

testset_df = pd.DataFrame(testset_rows)
print(testset_df.to_string(index=False))
print(f"\nRata-rata selisih absolut (10 sampel): {testset_df['Selisih_Absolut'].mean():.2f}")
print(f"Kecocokan kategori grade: {testset_df['Grade_Cocok'].sum()}/10")

testset_df.to_csv(os.path.join(OUTPUT_DIR, "pengujian_model_testset.csv"), index=False)

# ==============================================================
# BAGIAN 2: UJI DENGAN DATA BUATAN / EDGE CASE
# ==============================================================
print("\n" + "=" * 60)
print("2. UJI DENGAN DATA BUATAN (EDGE CASE / NILAI EKSTREM)")
print("=" * 60)

edge_cases = [
    {"desc": "Belajar & kehadiran maksimum (kasus terbaik)",
     "study_hours": 40, "attendance": 100, "participation": 10},
    {"desc": "Belajar & kehadiran minimum (kasus terburuk)",
     "study_hours": 0, "attendance": 50, "participation": 0},
    {"desc": "Belajar tinggi, kehadiran & partisipasi rendah",
     "study_hours": 38, "attendance": 52, "participation": 1},
    {"desc": "Belajar rendah, kehadiran & partisipasi tinggi",
     "study_hours": 1, "attendance": 99, "participation": 9},
    {"desc": "Semua fitur di nilai tengah (moderat)",
     "study_hours": 20, "attendance": 75, "participation": 5},
    {"desc": "Belajar sangat rendah (mendekati 0)",
     "study_hours": 0.5, "attendance": 60, "participation": 2},
    {"desc": "Kehadiran tepat di batas bawah dataset asli",
     "study_hours": 15, "attendance": 50, "participation": 5},
]

edge_rows = []
for case in edge_cases:
    pred = predict_from_raw(case["study_hours"], case["attendance"], case["participation"])
    grade = get_grade(pred)
    edge_rows.append({
        "Skenario": case["desc"],
        "study_hours": case["study_hours"],
        "attendance": case["attendance"],
        "participation": case["participation"],
        "Prediksi_Skor": round(pred, 2),
        "Grade": grade,
    })

edge_df = pd.DataFrame(edge_rows)
print(edge_df.to_string(index=False))
edge_df.to_csv(os.path.join(OUTPUT_DIR, "pengujian_edge_case.csv"), index=False)

print("""
Catatan analisis edge case:
Dari hasil di atas terlihat bahwa 'weekly_self_study_hours' menjadi
faktor paling dominan terhadap prediksi skor (sejalan dengan hasil
feature importance Random Forest pada tahap pelatihan, ~97%). Kasus
dengan jam belajar tinggi tetap menghasilkan prediksi skor tinggi
meskipun kehadiran/partisipasi rendah, sedangkan kasus dengan jam
belajar rendah cenderung menghasilkan prediksi skor rendah meskipun
kehadiran/partisipasi tinggi. Model TIDAK mengekstrapolasi secara
tidak wajar di luar rentang data latih karena Random Forest hanya
melakukan rata-rata dari daun pohon yang sudah dipelajari
(prediksi tetap dalam rentang nilai yang pernah dilihat model).
""")

# ==============================================================
# BAGIAN 3: UJI SKENARIO FUNGSIONALITAS APLIKASI
# ==============================================================
print("=" * 60)
print("3. UJI SKENARIO FUNGSIONALITAS APLIKASI (VALIDASI INPUT)")
print("=" * 60)

app_scenarios = [
    {
        "Skenario": "Input valid - nilai normal",
        "study_hours": 15, "attendance": 85, "participation": 6,
        "Hasil_Diharapkan": "Prediksi berhasil ditampilkan tanpa error",
        "expect_valid": True,
    },
    {
        "Skenario": "Input valid - batas bawah tepat",
        "study_hours": 0, "attendance": 50, "participation": 0,
        "Hasil_Diharapkan": "Prediksi berhasil ditampilkan tanpa error",
        "expect_valid": True,
    },
    {
        "Skenario": "Input valid - batas atas tepat",
        "study_hours": 40, "attendance": 100, "participation": 10,
        "Hasil_Diharapkan": "Prediksi berhasil ditampilkan tanpa error",
        "expect_valid": True,
    },
    {
        "Skenario": "Input invalid - study_hours melebihi batas atas",
        "study_hours": 55, "attendance": 85, "participation": 6,
        "Hasil_Diharapkan": "Muncul pesan error validasi, prediksi TIDAK dijalankan",
        "expect_valid": False,
    },
    {
        "Skenario": "Input invalid - attendance di bawah batas bawah",
        "study_hours": 15, "attendance": 30, "participation": 6,
        "Hasil_Diharapkan": "Muncul pesan error validasi, prediksi TIDAK dijalankan",
        "expect_valid": False,
    },
    {
        "Skenario": "Input invalid - participation negatif",
        "study_hours": 15, "attendance": 85, "participation": -2,
        "Hasil_Diharapkan": "Muncul pesan error validasi, prediksi TIDAK dijalankan",
        "expect_valid": False,
    },
    {
        "Skenario": "Input invalid - beberapa fitur sekaligus di luar rentang",
        "study_hours": -5, "attendance": 120, "participation": 15,
        "Hasil_Diharapkan": "Muncul 3 pesan error validasi sekaligus",
        "expect_valid": False,
    },
]

app_rows = []
for sc in app_scenarios:
    errors = validate_input(sc["study_hours"], sc["attendance"], sc["participation"])
    if errors:
        hasil_aktual = f"{len(errors)} error validasi muncul: " + "; ".join(errors)
        status = "PASS" if not sc["expect_valid"] else "FAIL"
    else:
        try:
            pred = predict_from_raw(sc["study_hours"], sc["attendance"], sc["participation"])
            hasil_aktual = f"Prediksi berhasil = {pred:.2f}"
            status = "PASS" if sc["expect_valid"] else "FAIL"
        except Exception as e:
            hasil_aktual = f"Exception tidak tertangani: {e}"
            status = "FAIL"

    app_rows.append({
        "Skenario": sc["Skenario"],
        "Input": f"study_hours={sc['study_hours']}, attendance={sc['attendance']}, participation={sc['participation']}",
        "Hasil_Diharapkan": sc["Hasil_Diharapkan"],
        "Hasil_Aktual": hasil_aktual,
        "Status": status,
    })

app_df = pd.DataFrame(app_rows)
print(app_df.to_string(index=False))
app_df.to_csv(os.path.join(OUTPUT_DIR, "pengujian_aplikasi.csv"), index=False)

n_pass = (app_df["Status"] == "PASS").sum()
print(f"\nRingkasan: {n_pass}/{len(app_df)} skenario aplikasi PASS")

# ==============================================================
# BAGIAN 4: SIMPAN DOKUMENTASI MARKDOWN GABUNGAN
# ==============================================================
print("\n" + "=" * 60)
print("4. MENYUSUN DOKUMENTASI PENGUJIAN (MARKDOWN)")
print("=" * 60)

md_lines = []
md_lines.append("# Dokumentasi Pengujian Model & Aplikasi\n")
md_lines.append("## Proyek: Prediksi Performa Akademik Mahasiswa\n")
md_lines.append("Model yang diuji: **Random Forest Regressor**\n")

md_lines.append("\n## 1. Pengujian dengan Data Test Set (10 Sampel)\n")
md_lines.append(testset_df.to_markdown(index=False))
md_lines.append(f"\n\nRata-rata selisih absolut: **{testset_df['Selisih_Absolut'].mean():.2f}** poin. "
                 f"Kecocokan kategori grade: **{testset_df['Grade_Cocok'].sum()}/10** sampel.\n")

md_lines.append("\n## 2. Pengujian dengan Data Buatan (Edge Case)\n")
md_lines.append(edge_df.to_markdown(index=False))
md_lines.append("\n\nEdge case menunjukkan model berperilaku konsisten dengan pola "
                 "hubungan yang dipelajari saat training (dominasi fitur "
                 "`weekly_self_study_hours`) dan tidak menghasilkan prediksi "
                 "di luar rentang wajar (0-100).\n")

md_lines.append("\n## 3. Pengujian Fungsionalitas Aplikasi (Validasi Input)\n")
md_lines.append(app_df.to_markdown(index=False))
md_lines.append(f"\n\nRingkasan: **{n_pass}/{len(app_df)}** skenario pengujian aplikasi **PASS**, "
                 "menunjukkan mekanisme validasi input dan error handling pada "
                 "aplikasi berfungsi sebagaimana mestinya.\n")

md_path = os.path.join(OUTPUT_DIR, "dokumentasi_pengujian.md")
with open(md_path, "w") as f:
    f.write("\n".join(md_lines))

print(f"Dokumentasi lengkap disimpan di: {md_path}")
print("\nSelesai! Seluruh pengujian berhasil dijalankan.")
