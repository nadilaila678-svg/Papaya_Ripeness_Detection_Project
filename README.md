# Papaya Ripeness Detection

Aplikasi klasifikasi kematangan buah pepaya berdasarkan warna menggunakan Python, Streamlit, OpenCV, dan Random Forest.

## Fitur
- Upload foto pepaya JPG/JPEG/PNG.
- Ekstraksi fitur warna HSV dengan OpenCV.
- Prediksi tiga kelas: Mentah, Matang, Terlalu matang.
- Skor keyakinan, probabilitas kelas, grafik warna, dan unduhan CSV.

## Struktur folder
```text
fruit_ripeness_app/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    └── pepaya.joblib
```

## Menjalankan di Windows
1. Ekstrak ZIP dan buka folder proyek.
2. Buka CMD/Terminal di folder tersebut.
3. Buat lingkungan virtual: `python -m venv venv`
4. Aktifkan: `venv\\Scripts\\activate`
5. Instal pustaka: `pip install -r requirements.txt`
6. Latih model jika diperlukan: `python train_model.py`
7. Jalankan aplikasi: `streamlit run app.py`
8. Buka alamat yang tampil, biasanya `http://localhost:8501`.

## Deployment Streamlit Community Cloud
Unggah seluruh isi folder proyek ke GitHub, termasuk `models/pepaya.joblib`. Di Streamlit Community Cloud, pilih repository, branch, dan file utama `app.py`, lalu Deploy.

## Cara kerja
1. Pengguna mengunggah foto pepaya.
2. OpenCV mengubah gambar RGB menjadi HSV.
3. Program menghitung statistik HSV dan proporsi warna hijau, kuning, oranye, dan cokelat pada area tengah gambar.
4. Random Forest memprediksi tingkat kematangan.
5. Streamlit menampilkan prediksi, probabilitas, dan grafik warna.

## Batasan
Model bawaan dilatih dengan data fitur sintetis, bukan foto pepaya nyata. Skor validasi sintetis bukan ukuran akurasi foto nyata. Untuk tugas penelitian yang lebih kuat, kumpulkan foto pepaya asli pada berbagai kondisi pencahayaan dan varietas, beri label, lalu latih dan evaluasi model dengan pemisahan data train/validation/test.
