"""
==============================================================
app.py
Proyek UAS: Prediksi Performa Akademik Mahasiswa
Aplikasi Web (Streamlit) - Model: Random Forest Regressor
==============================================================
Cara menjalankan (dari folder project, lewat terminal VS Code):
    streamlit run app/app.py
==============================================================
"""

import streamlit as st
import joblib
import json
import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 0. Konfigurasi halaman & path
# ------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Performa Akademik Mahasiswa",
    page_icon="🎓",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(MODEL_DIR, "model_random_forest.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "feature_columns.json")
METRIC_PATH = os.path.join(OUTPUT_DIR, "hasil_evaluasi.csv")


# ------------------------------------------------------------
# 1. Load model, scaler, & metrik (di-cache agar tidak reload tiap interaksi)
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_PATH) as f:
        feature_cols = json.load(f)
    return model, scaler, feature_cols


@st.cache_data
def load_metrics():
    if os.path.exists(METRIC_PATH):
        df = pd.read_csv(METRIC_PATH)
        row = df[df["Model"] == "Random Forest"]
        if not row.empty:
            return {
                "r2": float(row["R2"].values[0]),
                "rmse": float(row["RMSE"].values[0]),
                "mae": float(row["MAE"].values[0]),
            }
    # Nilai fallback jika file metrik belum tersedia
    return {"r2": None, "rmse": None, "mae": None}


try:
    model, scaler, FEATURE_COLS = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

metrics = load_metrics()

# ------------------------------------------------------------
# 2. Fungsi bantu: kategori grade & interpretasi
# ------------------------------------------------------------
def get_grade(score: float) -> str:
    """Konversi total_score menjadi kategori huruf, mengikuti
    ambang batas yang konsisten dengan dataset asli."""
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


GRADE_INFO = {
    "A": ("🟢", "Sangat Baik", "Performa akademik sangat baik. Pertahankan pola belajar saat ini."),
    "B": ("🔵", "Baik", "Performa akademik baik. Sedikit peningkatan konsistensi belajar dapat membantu mencapai nilai A."),
    "C": ("🟡", "Cukup", "Performa akademik cukup. Disarankan menambah jam belajar mandiri dan kehadiran."),
    "D": ("🟠", "Kurang", "Performa akademik kurang. Perlu perbaikan signifikan pada jam belajar dan kehadiran kelas."),
    "F": ("🔴", "Sangat Kurang", "Performa akademik sangat rendah/berisiko tidak lulus. Disarankan konsultasi akademik segera."),
}


# ------------------------------------------------------------
# 3. Sidebar: informasi model
# ------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.markdown("**Model digunakan:** Random Forest Regressor")
    if metrics["r2"] is not None:
        st.metric("R² Score (data uji)", f"{metrics['r2']:.3f}")
        st.metric("RMSE (data uji)", f"{metrics['rmse']:.3f}")
        st.metric("MAE (data uji)", f"{metrics['mae']:.3f}")
    else:
        st.info(
            "File hasil evaluasi belum ditemukan. Jalankan "
            "`src/03_evaluate_models.py` terlebih dahulu agar "
            "metrik model tampil di sini."
        )
    st.markdown("---")
    st.markdown(
        "**Fitur input:**\n"
        "- Weekly Self Study Hours\n"
        "- Attendance Percentage\n"
        "- Class Participation"
    )
    st.markdown("---")
    st.caption(
        "Dibuat untuk proyek UAS Kecerdasan Buatan — "
        "Prediksi Performa Akademik Mahasiswa."
    )

# ------------------------------------------------------------
# 4. Halaman utama: form input
# ------------------------------------------------------------
st.title("🎓 Prediksi Performa Akademik Mahasiswa")
st.write(
    "Masukkan data belajar mahasiswa di bawah ini untuk memprediksi "
    "**total skor akademik** menggunakan model Random Forest."
)

if not model_loaded:
    st.error(
        f"Model belum berhasil dimuat. Pastikan Anda sudah menjalankan "
        f"`src/01_preprocessing.py` dan `src/02_train_models.py` "
        f"sebelum menjalankan aplikasi ini.\n\nDetail error: {load_error}"
    )
    st.stop()

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.slider(
            "📚 Weekly Self Study Hours",
            min_value=0.0, max_value=40.0, value=15.0, step=0.5,
            help="Jumlah jam belajar mandiri per minggu (0–40 jam).",
        )
        attendance = st.slider(
            "🏫 Attendance Percentage (%)",
            min_value=50.0, max_value=100.0, value=85.0, step=0.5,
            help="Persentase kehadiran di kelas (50–100%).",
        )

    with col2:
        participation = st.slider(
            "🙋 Class Participation",
            min_value=0.0, max_value=10.0, value=6.0, step=0.5,
            help="Skor partisipasi kelas (0–10).",
        )
        st.write("")  # spacer

    submitted = st.form_submit_button("🔮 Prediksi", use_container_width=True)

# ------------------------------------------------------------
# 5. Validasi input & proses prediksi
# ------------------------------------------------------------
def validate_input(sh, att, part):
    errors = []
    if not (0 <= sh <= 40):
        errors.append("Weekly Self Study Hours harus berada pada rentang 0–40 jam.")
    if not (50 <= att <= 100):
        errors.append("Attendance Percentage harus berada pada rentang 50–100%.")
    if not (0 <= part <= 10):
        errors.append("Class Participation harus berada pada rentang 0–10.")
    return errors


if submitted:
    errors = validate_input(study_hours, attendance, participation)

    if errors:
        for err in errors:
            st.error(f"⚠️ {err}")
    else:
        try:
            # Susun input sesuai urutan fitur asli, lalu standardisasi
            # menggunakan scaler yang sama seperti saat training.
            input_raw = pd.DataFrame(
                [[study_hours, attendance, participation]],
                columns=["weekly_self_study_hours", "attendance_percentage", "class_participation"],
            )
            input_scaled = scaler.transform(input_raw)

            pred_score = model.predict(input_scaled)[0]
            pred_score = float(np.clip(pred_score, 0, 100))
            grade = get_grade(pred_score)
            icon, label, interpretation = GRADE_INFO[grade]

            st.markdown("---")
            st.subheader("📊 Hasil Prediksi")

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Prediksi Total Score", f"{pred_score:.1f} / 100")
            with c2:
                st.metric("Kategori Performa", f"{icon} {grade} ({label})")

            st.info(f"**Interpretasi:** {interpretation}")

            with st.expander("Lihat detail input yang digunakan"):
                st.write(input_raw)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")

st.markdown("---")
st.caption(
    "⚠️ Catatan: prediksi ini bersifat estimatif berdasarkan model "
    "Machine Learning dan tidak menggantikan evaluasi akademik resmi."
)
