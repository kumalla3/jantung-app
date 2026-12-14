# Sistem Peringatan Dini Risiko Penyakit Jantung Menggunakan Machine Learning

## Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning untuk melakukan klasifikasi penyakit jantung berdasarkan data pasien menggunakan dataset UCI Heart Disease.

Tujuan proyek ini adalah membangun model klasifikasi yang mampu mempelajari pola dari atribut kesehatan pasien untuk memperkirakan apakah suatu data pasien termasuk kategori tidak terindikasi penyakit jantung atau terindikasi penyakit jantung.

Proyek dikembangkan menggunakan metode utama Logistic Regression dan membandingkannya dengan beberapa pendekatan Machine Learning lainnya. Proses pengerjaan mengikuti tahapan CRISP-DM (Cross-Industry Standard Process for Data Mining).

Hasil model kemudian diimplementasikan dalam aplikasi berbasis web menggunakan Streamlit sebagai bentuk deployment.

**Catatan:** Aplikasi ini merupakan prototipe pembelajaran dan bukan alat diagnosis medis atau pengganti pemeriksaan tenaga kesehatan.

---

## Identitas Proyek

| Keterangan | Informasi |
|---|---|
| Nama | Nabella Putri Kumalla |
| Kelas | 3B |
| Mata Kuliah | Sistem Cerdas |
| Topik | Klasifikasi Penyakit Jantung |
| Metode utama | Logistic Regression |
| Model pembanding | Random Forest |
| Dataset | UCI Heart Disease |
| Bahasa pemrograman | Python |
| Platform analisis | Google Colab |
| Platform deployment | Streamlit |

---

## Tujuan Proyek

1. Memahami karakteristik dataset penyakit jantung.
2. Melakukan pengolahan dan persiapan data sebelum pemodelan.
3. Membangun model klasifikasi penyakit jantung menggunakan Machine Learning.
4. Membandingkan performa beberapa pendekatan model.
5. Mengevaluasi hasil klasifikasi menggunakan metrik evaluasi.
6. Mengimplementasikan model terbaik ke dalam aplikasi Streamlit.

---

## Dataset

Dataset yang digunakan adalah **UCI Heart Disease** dengan nama file `heart_disease_uci.csv`.

Informasi dataset:

- Jumlah data: 920 baris.
- Jumlah kolom: 16 kolom menurut deskripsi notebook.
- Format: CSV.
- Jenis data: Numerik dan kategorikal.
- Sumber: UCI Heart Disease Dataset.

### Atribut Dataset

| Atribut | Keterangan |
|---|---|
| age | Usia pasien |
| sex | Jenis kelamin |
| cp | Jenis nyeri dada |
| trestbps | Tekanan darah saat istirahat |
| chol | Kadar kolesterol |
| fbs | Gula darah puasa |
| restecg | Hasil elektrokardiografi |
| thalch | Denyut jantung maksimum |
| exang | Angina akibat olahraga |
| oldpeak | Depresi ST |
| slope | Kemiringan segmen ST |
| ca | Jumlah pembuluh darah utama |
| thal | Hasil pemeriksaan thalium |
| num | Label penyakit jantung |

### Target Klasifikasi

Target asli menggunakan kolom `num`, kemudian diubah menjadi klasifikasi biner:

- **Kelas 0:** Tidak ada penyakit jantung (`num = 0`).
- **Kelas 1:** Ada penyakit jantung (`num > 0`).

---

## Metodologi CRISP-DM

Proyek ini menggunakan enam tahapan CRISP-DM.

### 1. Business Understanding

Tahap ini membahas permasalahan dan tujuan proyek, yaitu memanfaatkan data pasien untuk mempelajari pola yang berhubungan dengan keberadaan penyakit jantung.

### 2. Data Understanding

Tahapan ini meliputi:

- Memuat dataset.
- Memeriksa struktur dan tipe data.
- Melakukan statistik deskriptif.
- Memeriksa missing value.
- Memeriksa data duplikat.
- Melihat distribusi kelas target.
- Melakukan Exploratory Data Analysis (EDA).
- Membuat visualisasi data.

### 3. Data Preparation

Tahapan persiapan data meliputi:

- Data cleaning.
- Penanganan missing value.
- Pemeriksaan outlier.
- Pembentukan target klasifikasi biner.
- Pemilihan fitur.
- Train-Test Split dengan rasio 80:20.
- Stratified sampling.
- Imputasi fitur numerik dan kategorikal.
- StandardScaler untuk fitur numerik.
- One-Hot Encoding untuk fitur kategorikal.
- Penggunaan Pipeline untuk mencegah data leakage.

### 4. Modeling

Tahap pemodelan menggunakan tiga pendekatan:

**Model 1 – Logistic Regression**

Digunakan sebagai model utama untuk melakukan klasifikasi penyakit jantung.

**Model 2 – Logistic Regression dengan Class Weight**

Menggunakan `class_weight='balanced'` untuk menyesuaikan bobot berdasarkan distribusi kelas pada data latih.

**Model 3 – Random Forest dengan GridSearchCV**

Digunakan sebagai model pembanding dengan pencarian kombinasi hyperparameter terbaik.

Validasi model menggunakan Stratified 5-Fold Cross-Validation dengan metrik:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Pemilihan model dilakukan berdasarkan rata-rata F1-score Cross-Validation pada data latih.

### 5. Evaluation

Evaluasi dilakukan menggunakan data testing yang tidak digunakan saat pelatihan model.

Metrik evaluasi meliputi:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification Report
- Confusion Matrix
- ROC Curve

Selain itu, dilakukan pemeriksaan indikasi overfitting dan data leakage.

Hasil akhir evaluasi mengikuti output aktual ketika notebook dijalankan.

### 6. Deployment

Tahap deployment dilakukan secara terpisah menggunakan aplikasi Streamlit.

Aplikasi menyediakan antarmuka untuk memasukkan data pasien dan menampilkan hasil prediksi berdasarkan model Machine Learning yang telah dilatih.

---

## Algoritma yang Digunakan

### Logistic Regression

Logistic Regression merupakan algoritma klasifikasi yang digunakan untuk memperkirakan probabilitas suatu data masuk ke dalam kelas tertentu.

Algoritma ini menjadi metode utama karena sesuai dengan fokus tugas klasifikasi sebelumnya.

### Random Forest

Random Forest merupakan algoritma ensemble yang menggabungkan beberapa decision tree untuk menghasilkan prediksi klasifikasi.

Dalam proyek ini, Random Forest digunakan sebagai model pembanding dan dioptimalkan menggunakan GridSearchCV.

---

## Tools dan Library

| Tools / Library | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Google Colab | Pengolahan data dan pemodelan |
| Pandas | Manipulasi data |
| NumPy | Operasi numerik |
| Matplotlib | Visualisasi data |
| Seaborn | Visualisasi statistik |
| Scikit-learn | Machine Learning dan evaluasi |
| Joblib | Penyimpanan model |
| Streamlit | Pembuatan aplikasi web |

---

## Struktur Proyek

```text
Heart-Disease-Classification/
│
├── README.md
│
├── heart_disease_uci.csv
│
├── Final_Colab_Klasifikasi_Penyakit_Jantung.ipynb
│
├── app.py
│
├── model_klasifikasi_penyakit_jantung.joblib
│
└── requirements.txt
```

Keterangan:

- `README.md`: Dokumentasi proyek.
- `heart_disease_uci.csv`: Dataset penelitian.
- `Final_Colab_Klasifikasi_Penyakit_Jantung.ipynb`: Notebook Google Colab untuk tahapan 1–5 CRISP-DM.
- `app.py`: Program aplikasi Streamlit untuk deployment.
- `model_klasifikasi_penyakit_jantung.joblib`: Model Machine Learning yang telah disimpan.
- `requirements.txt`: Daftar library yang dibutuhkan aplikasi.

---

## Cara Menjalankan Google Colab

1. Buka Google Colab.
2. Upload notebook final dengan format `.ipynb`.
3. Jalankan setiap sel secara berurutan.
4. Upload dataset `heart_disease_uci.csv` ketika diminta.
5. Tunggu proses pengolahan data, pemodelan, dan evaluasi selesai.
6. Periksa hasil evaluasi model.

## Cara Menjalankan Streamlit

Pastikan Python dan library yang dibutuhkan sudah terinstal.

Install library:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

Aplikasi akan terbuka melalui browser pada alamat lokal yang ditampilkan di terminal.

---

## Aplikasi Deployment Streamlit

**Nama aplikasi:**

Sistem Peringatan Dini Risiko Penyakit Jantung Menggunakan Machine Learning.

**Link aplikasi Streamlit:**

[ https://jantung-kumalla.streamlit.app ]

Fitur aplikasi:

1. Input data pasien.
2. Proses prediksi menggunakan model Machine Learning.
3. Menampilkan hasil klasifikasi.
4. Menampilkan probabilitas prediksi.
5. Menyediakan informasi hasil prediksi sebagai demonstrasi model.

---

## Keterbatasan Proyek

1. Dataset yang digunakan berjumlah 920 baris sehingga belum tentu mewakili seluruh populasi.
2. Dataset memiliki sejumlah missing value pada beberapa atribut.
3. Data berasal dari beberapa sumber studi.
4. Artikel penelitian rujukan menggunakan dataset BRFSS 2015, sedangkan proyek ini menggunakan UCI Heart Disease.
5. Model belum melalui validasi klinis eksternal.
6. Hasil prediksi hanya digunakan untuk kebutuhan pembelajaran dan demonstrasi Machine Learning.

---

## Kesimpulan

Proyek ini menerapkan tahapan CRISP-DM untuk membangun model klasifikasi penyakit jantung menggunakan dataset UCI Heart Disease.

Logistic Regression digunakan sebagai metode utama, sedangkan Logistic Regression dengan Class Weight dan Random Forest digunakan sebagai model pembanding.

Model dipilih berdasarkan hasil Stratified 5-Fold Cross-Validation dan dievaluasi menggunakan data testing. Selanjutnya, model diimplementasikan ke dalam aplikasi berbasis web menggunakan Streamlit sebagai bentuk deployment.

Proyek ini diharapkan dapat memberikan pemahaman mengenai penerapan Machine Learning dalam klasifikasi data kesehatan, mulai dari pengolahan data hingga implementasi model dalam aplikasi.
