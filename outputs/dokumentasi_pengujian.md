# Dokumentasi Pengujian Model & Aplikasi

## Proyek: Prediksi Performa Akademik Mahasiswa

Model yang diuji: **Random Forest Regressor**


## 1. Pengujian dengan Data Test Set (10 Sampel)

|   No |   study_hours |   attendance |   participation |   Aktual |   Prediksi |   Selisih_Absolut | Grade_Aktual   | Grade_Prediksi   | Grade_Cocok   |
|-----:|--------------:|-------------:|----------------:|---------:|-----------:|------------------:|:---------------|:-----------------|:--------------|
|    1 |          13.5 |         77.5 |             7.5 |     76.5 |      83.79 |              7.29 | B              | B                | True          |
|    2 |          18.8 |         62.8 |             8.2 |    100   |      93.55 |              6.45 | A              | A                | True          |
|    3 |           8.2 |         92.5 |             7.4 |     64.8 |      72.02 |              7.22 | C              | B                | False         |
|    4 |          13.6 |         82.6 |             5.4 |     78.3 |      84.35 |              6.05 | B              | B                | True          |
|    5 |          11.8 |         78.4 |             4.8 |     66.7 |      79.1  |             12.4  | C              | B                | False         |
|    6 |           3.4 |        100   |             3   |     51.9 |      57.76 |              5.86 | D              | C                | False         |
|    7 |          16.9 |         86.2 |             5.7 |     86.7 |      90.79 |              4.09 | A              | A                | True          |
|    8 |          10.4 |         96.4 |             3.8 |     75.3 |      74.95 |              0.35 | B              | B                | True          |
|    9 |          20.1 |         78.5 |             2.2 |    100   |      95.85 |              4.15 | A              | A                | True          |
|   10 |          13.6 |         84.7 |             5   |     68.9 |      84.36 |             15.46 | C              | B                | False         |


Rata-rata selisih absolut: **6.93** poin. Kecocokan kategori grade: **6/10** sampel.


## 2. Pengujian dengan Data Buatan (Edge Case)

| Skenario                                       |   study_hours |   attendance |   participation |   Prediksi_Skor | Grade   |
|:-----------------------------------------------|--------------:|-------------:|----------------:|----------------:|:--------|
| Belajar & kehadiran maksimum (kasus terbaik)   |          40   |          100 |              10 |           99.9  | A       |
| Belajar & kehadiran minimum (kasus terburuk)   |           0   |           50 |               0 |           46.28 | D       |
| Belajar tinggi, kehadiran & partisipasi rendah |          38   |           52 |               1 |           99.9  | A       |
| Belajar rendah, kehadiran & partisipasi tinggi |           1   |           99 |               9 |           53.08 | D       |
| Semua fitur di nilai tengah (moderat)          |          20   |           75 |               5 |           97.05 | A       |
| Belajar sangat rendah (mendekati 0)            |           0.5 |           60 |               2 |           49.35 | D       |
| Kehadiran tepat di batas bawah dataset asli    |          15   |           50 |               5 |           85.89 | A       |


Edge case menunjukkan model berperilaku konsisten dengan pola hubungan yang dipelajari saat training (dominasi fitur `weekly_self_study_hours`) dan tidak menghasilkan prediksi di luar rentang wajar (0-100).


## 3. Pengujian Fungsionalitas Aplikasi (Validasi Input)

| Skenario                                                 | Input                                            | Hasil_Diharapkan                                       | Hasil_Aktual                                                                                                                                                  | Status   |
|:---------------------------------------------------------|:-------------------------------------------------|:-------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------|
| Input valid - nilai normal                               | study_hours=15, attendance=85, participation=6   | Prediksi berhasil ditampilkan tanpa error              | Prediksi berhasil = 86.98                                                                                                                                     | PASS     |
| Input valid - batas bawah tepat                          | study_hours=0, attendance=50, participation=0    | Prediksi berhasil ditampilkan tanpa error              | Prediksi berhasil = 46.28                                                                                                                                     | PASS     |
| Input valid - batas atas tepat                           | study_hours=40, attendance=100, participation=10 | Prediksi berhasil ditampilkan tanpa error              | Prediksi berhasil = 99.90                                                                                                                                     | PASS     |
| Input invalid - study_hours melebihi batas atas          | study_hours=55, attendance=85, participation=6   | Muncul pesan error validasi, prediksi TIDAK dijalankan | 1 error validasi muncul: weekly_self_study_hours di luar rentang 0-40                                                                                         | PASS     |
| Input invalid - attendance di bawah batas bawah          | study_hours=15, attendance=30, participation=6   | Muncul pesan error validasi, prediksi TIDAK dijalankan | 1 error validasi muncul: attendance_percentage di luar rentang 50-100                                                                                         | PASS     |
| Input invalid - participation negatif                    | study_hours=15, attendance=85, participation=-2  | Muncul pesan error validasi, prediksi TIDAK dijalankan | 1 error validasi muncul: class_participation di luar rentang 0-10                                                                                             | PASS     |
| Input invalid - beberapa fitur sekaligus di luar rentang | study_hours=-5, attendance=120, participation=15 | Muncul 3 pesan error validasi sekaligus                | 3 error validasi muncul: weekly_self_study_hours di luar rentang 0-40; attendance_percentage di luar rentang 50-100; class_participation di luar rentang 0-10 | PASS     |


Ringkasan: **7/7** skenario pengujian aplikasi **PASS**, menunjukkan mekanisme validasi input dan error handling pada aplikasi berfungsi sebagaimana mestinya.
