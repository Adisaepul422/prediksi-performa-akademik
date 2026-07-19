# Deskripsi Dataset — Bagian Artikel Jurnal

## Deskripsi Dataset

Penelitian ini menggunakan dataset **"Student Performance Dataset"** yang
diperoleh dari platform Kaggle, diunggah oleh pengguna *nabeelqureshitiii*,
dan dapat diakses melalui tautan:
`https://www.kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset`.
Dataset ini berisi data performa akademik mahasiswa yang terdiri dari
**1.000.000 baris data (record)** dan **6 kolom (atribut)**, tanpa nilai
yang hilang (*missing value*) maupun data duplikat.

Kolom-kolom yang terdapat dalam dataset adalah sebagai berikut:

| Kolom | Tipe Data | Keterangan |
|---|---|---|
| `student_id` | Integer | Identitas unik tiap mahasiswa |
| `weekly_self_study_hours` | Numerik (float) | Jumlah jam belajar mandiri per minggu (rentang 0–40 jam) |
| `attendance_percentage` | Numerik (float) | Persentase kehadiran mahasiswa di kelas (rentang 50–100%) |
| `class_participation` | Numerik (float) | Skor partisipasi mahasiswa di kelas (rentang 0–10) |
| `total_score` | Numerik (float) | Skor akademik total mahasiswa (rentang 9,4–100), digunakan sebagai **variabel target (label)** |
| `grade` | Kategorikal | Kategori huruf performa (A, B, C, D, F) hasil konversi dari `total_score` |

Dalam penelitian ini, tiga fitur digunakan sebagai variabel prediktor
(input model), yaitu `weekly_self_study_hours`, `attendance_percentage`,
dan `class_participation`, sedangkan `total_score` digunakan sebagai
variabel target yang diprediksi.

## Karakteristik Data

Berdasarkan hasil eksplorasi data (statistik deskriptif), diperoleh
karakteristik sebagai berikut:

- **weekly_self_study_hours**: rata-rata 15,03 jam per minggu dengan
  standar deviasi 6,90 jam, rentang nilai 0–40 jam.
- **attendance_percentage**: rata-rata 84,71% dengan standar deviasi
  9,42%, rentang nilai 50–100%.
- **class_participation**: rata-rata 5,99 dengan standar deviasi 1,96,
  rentang nilai 0–10.
- **total_score**: rata-rata 84,28 dengan standar deviasi 15,43,
  rentang nilai 9,4–100.

Distribusi kategori `grade` pada dataset menunjukkan proporsi yang
tidak seimbang (*imbalanced*), dengan mayoritas mahasiswa berada pada
kategori A (54,86%), diikuti B (25,82%), C (14,20%), D (4,50%), dan F
(0,62%).

Analisis korelasi antar fitur menunjukkan temuan yang menarik: fitur
`weekly_self_study_hours` memiliki korelasi yang kuat dan positif
terhadap `total_score` (r ≈ 0,81), sedangkan `attendance_percentage`
dan `class_participation` menunjukkan korelasi yang sangat lemah,
mendekati nol, terhadap `total_score` (masing-masing r ≈ -0,001 dan
r ≈ 0,001). Temuan ini mengindikasikan bahwa dalam dataset ini, jam
belajar mandiri merupakan faktor yang secara statistik paling
dominan memengaruhi skor akademik mahasiswa, sementara kehadiran
dan partisipasi kelas memiliki pengaruh yang jauh lebih kecil
terhadap variabel target — sebuah temuan yang sebaiknya didiskusikan
sebagai keterbatasan dan bahan interpretasi dalam artikel, karena
berbeda dari asumsi umum yang menyatakan kehadiran dan partisipasi
juga berperan besar terhadap performa akademik.

## Sumber Data

- **Nama dataset**: Student Performance Dataset
- **Sumber**: Kaggle (diunggah oleh nabeelqureshitiii)
- **Tautan**: https://www.kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset
- **Jumlah data**: 1.000.000 baris, 6 kolom
- **Lisensi/akses**: mengikuti ketentuan lisensi yang tercantum pada
  halaman dataset di Kaggle (perlu dicantumkan sesuai lisensi yang
  berlaku saat pengambilan data, silakan periksa kembali halaman
  dataset untuk detail lisensinya)
