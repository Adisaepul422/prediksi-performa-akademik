# Hasil dan Analisis Evaluasi Model

## Tabel Ringkasan Hasil Evaluasi

| Model | MAE | MSE | RMSE | R² (test set) | R² rata-rata (5-Fold CV) | RMSE rata-rata (5-Fold CV) |
|---|---|---|---|---|---|---|
| Linear Regression | 7,161 | 80,935 | 8,996 | 0,660 | 0,659 (± 0,012) | 8,824 (± 0,202) |
| Random Forest | 6,117 | 67,837 | 8,236 | **0,715** | 0,695 (± 0,008) | **8,343** (± 0,113) |
| SVR | **6,061** | 69,930 | 8,362 | 0,706 | **0,700** (± 0,010) | 8,274 (± 0,190) |

*(Nilai di atas dihasilkan langsung dari eksekusi `src/03_evaluate_models.py`
pada dataset ini. Evaluasi MAE/MSE/RMSE/R² dilakukan pada 200.000 baris
data uji yang tidak digunakan sama sekali saat pelatihan.)*

## 1. Model Terbaik dan Alasannya

Berdasarkan evaluasi pada data uji, **Random Forest Regressor**
menghasilkan nilai **R² tertinggi (0,715)** dan **RMSE terendah
(8,236)** dibandingkan dua model lainnya, menjadikannya model dengan
performa terbaik secara keseluruhan pada data uji. Model ini mampu
menjelaskan sekitar 71,5% variansi `total_score` mahasiswa
berdasarkan tiga fitur input yang digunakan.

SVR sebenarnya mencatat **MAE sedikit lebih rendah (6,061 vs 6,117)**
dan **R² rata-rata cross-validation sedikit lebih tinggi (0,700 vs
0,695)** dibandingkan Random Forest, menunjukkan bahwa performa kedua
model ini **relatif sebanding**. Namun demikian, Random Forest tetap
dipilih sebagai model terbaik karena:
1. Memberikan R² tertinggi dan RMSE terendah pada data uji berskala
   besar (200.000 baris), yang merupakan indikator generalisasi paling
   representatif dalam penelitian ini.
2. Dilatih pada subsample data yang jauh lebih besar (60.000 baris)
   dibandingkan SVR (4.000 baris), sehingga hasilnya berpotensi lebih
   stabil dan representatif terhadap keseluruhan populasi data.
3. Menyediakan interpretasi tambahan berupa *feature importance*
   yang bermanfaat untuk analisis lanjutan, sedangkan SVR bersifat
   lebih "kotak hitam" (*black-box*).

Kedua model (Random Forest dan SVR) secara konsisten mengungguli
Linear Regression, yang mengindikasikan adanya **hubungan non-linear**
antara fitur input dan `total_score` yang tidak dapat sepenuhnya
ditangkap oleh model linear sederhana.

## 2. Interpretasi Nilai R² dan RMSE

- **R² (Coefficient of Determination)** mengukur proporsi variansi
  target yang dapat dijelaskan oleh model. Nilai R² = 0,715 pada
  Random Forest berarti model mampu menjelaskan 71,5% variasi skor
  akademik mahasiswa, sedangkan sisanya (28,5%) dipengaruhi oleh
  faktor-faktor lain yang tidak tercakup dalam ketiga fitur yang
  digunakan (misalnya faktor psikologis, kualitas pengajaran, atau
  variasi acak dalam proses penilaian).
- **RMSE (Root Mean Squared Error)** menyatakan rata-rata besar
  kesalahan prediksi dalam satuan yang sama dengan target (skor 0–100).
  RMSE Random Forest sebesar 8,236 berarti, secara rata-rata, prediksi
  model meleset sekitar ±8,2 poin dari skor aktual mahasiswa — sebuah
  margin yang cukup masuk akal untuk keperluan estimasi awal performa
  akademik, namun tetap perlu dipertimbangkan bila digunakan untuk
  pengambilan keputusan yang sangat presisi (misalnya penentuan
  kelulusan pada batas nilai tertentu).
- Kedekatan hasil **evaluasi test set** dan **cross-validation** pada
  ketiga model (selisih R² < 0,03) menunjukkan bahwa model relatif
  **stabil** dan tidak mengalami overfitting yang signifikan.

## 3. Kekurangan Masing-Masing Model

**Linear Regression:**
- Tidak mampu menangkap hubungan non-linear antar fitur, sehingga
  performanya (R² = 0,660) paling rendah di antara ketiga model.
- Sangat bergantung pada asumsi linearitas, homoskedastisitas, dan
  tidak adanya multikolinearitas, yang belum tentu terpenuhi pada
  data performa akademik yang kompleks.

**Random Forest Regressor:**
- Cenderung menjadi model *black-box* jika jumlah pohon dan kedalaman
  besar, meski masih menyediakan *feature importance* sebagai bentuk
  interpretasi parsial.
- Ukuran model (jumlah pohon x kedalaman) dapat menjadi besar dan
  lebih lambat saat inferensi dibandingkan Linear Regression,
  meskipun untuk aplikasi real-time skala kecil (seperti aplikasi
  Streamlit pada proyek ini) hal ini tidak menjadi masalah signifikan.
- Performa model bergantung pada kualitas tuning hyperparameter;
  pada penelitian ini, tuning menggunakan GridSearchCV pada subsample
  data karena keterbatasan sumber daya komputasi.

**Support Vector Regressor (SVR):**
- Kompleksitas komputasi yang tinggi (O(n²)-O(n³)) membuat SVR sulit
  diskalakan pada dataset besar; pada penelitian ini SVR hanya
  dilatih pada subsample 4.000 baris dari 800.000 baris data latih
  yang tersedia, yang berpotensi membatasi kemampuan generalisasinya
  dibandingkan jika dilatih pada data yang lebih banyak.
- Sangat sensitif terhadap pemilihan hyperparameter (`C`, `epsilon`,
  `gamma`), yang pada penelitian ini masih menggunakan nilai yang
  ditetapkan secara manual (belum melalui GridSearchCV secara
  menyeluruh karena keterbatasan waktu komputasi).
- Kurang memberikan interpretasi langsung terhadap kontribusi
  masing-masing fitur dibandingkan Random Forest.

## 4. Catatan Tambahan: Dominasi Fitur `weekly_self_study_hours`

Feature importance dari model Random Forest menunjukkan bahwa fitur
`weekly_self_study_hours` menyumbang **±97,3%** dari total importance,
sedangkan `attendance_percentage` dan `class_participation` masing-
masing hanya menyumbang sekitar 1,5% dan 1,2%. Temuan ini konsisten
dengan hasil analisis korelasi pada tahap eksplorasi data (lihat
`docs/01_deskripsi_dataset.md`), di mana kedua fitur tersebut memiliki
korelasi mendekati nol terhadap `total_score`. Hal ini sebaiknya
didiskusikan sebagai **keterbatasan dataset** dalam artikel — bahwa
performa model pada dasarnya didominasi oleh satu fitur saja, sehingga
generalisasi model untuk skenario di mana kehadiran/partisipasi lebih
berperan mungkin terbatas.
