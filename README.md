# Smart Crowd Monitoring

Aplikasi berbasis **Computer Vision** untuk mendeteksi dan menghitung orang, lalu mengklasifikasikan tingkat kepadatan kerumunan dari gambar atau video. Aplikasi dibuat dengan Streamlit dan menggunakan model YOLO yang telah dilatih untuk mendeteksi orang.

## Klasifikasi kepadatan

Kepadatan ditentukan dari **jumlah orang yang terdeteksi pada satu gambar atau satu frame video**. Ambang awal aplikasi adalah:

| Jumlah orang terdeteksi | Klasifikasi |
| --- | --- |
| 0–5 | **SEPI** |
| 6–15 | **NORMAL** |
| 16–25 | **PADAT** |
| Lebih dari 25 | **SANGAT PADAT** |

Nilai ambang tersebut dapat diubah melalui bagian **Ambang kepadatan** di sidebar. Klasifikasi ini adalah kategori berbasis jumlah deteksi, bukan pengukuran jumlah orang per meter persegi. Karena itu, hasilnya dapat dipengaruhi ukuran dan sudut pandang kamera, kondisi pencahayaan, oklusi, serta akurasi model.

## Teknologi yang digunakan

- **Python** — bahasa pemrograman aplikasi.
- **Streamlit** — antarmuka web untuk mengunggah media, mengatur parameter, dan melihat hasil.
- **Ultralytics YOLO** — inferensi deteksi objek; aplikasi memuat bobot `best.pt` dan memproses kelas orang (`classes=[0]`). Model ditampilkan sebagai YOLO11s fine-tuned CrowdHuman pada antarmuka aplikasi.
- **ByteTrack** — pelacakan objek pada video untuk memberikan ID pada deteksi orang antar-frame.
- **OpenCV** — membaca gambar/video, menggambar kotak deteksi dan overlay, serta menulis video hasil.
- **Pandas** — menyusun ringkasan hasil dan log per frame.
- **imageio-ffmpeg / FFmpeg** — mencoba mengonversi video hasil ke H.264 agar lebih kompatibel diputar di browser.

Dependensi Python tercantum di [`requirements.txt`](requirements.txt).

## Cara kerja sistem

1. Pengguna mengunggah file gambar atau video yang didukung.
2. Aplikasi membaca media dan menjalankan model YOLO dengan nilai **Confidence** dan **Image size** yang dipilih.
3. Model mendeteksi objek orang. Aplikasi menghitung kotak deteksi pada gambar atau frame yang sedang diproses.
4. Pada video, ByteTrack dijalankan secara persisten antar-frame untuk menampilkan ID pelacakan. Nilai people count tetap merupakan jumlah deteksi pada frame tersebut, bukan jumlah orang unik selama seluruh video.
5. Jumlah deteksi dipetakan ke label SEPI, NORMAL, PADAT, atau SANGAT PADAT menurut ambang yang sedang dipilih.
6. Aplikasi menampilkan hasil dengan kotak dan label, ringkasan, serta tabel log. Untuk video, grafik people counting juga ditampilkan.

Parameter **Frame skip (video)** menentukan selang frame yang dianalisis. Nilai `1` menganalisis setiap frame; nilai lebih besar melewati sebagian frame untuk mempercepat pemrosesan. Frame yang dilewati tetap ditulis ke video keluaran, tetapi tidak memiliki baris hasil pada log.

## Keluaran

- **Gambar:** pratinjau hasil deteksi dan unduhan JPG.
- **Video:** pratinjau video beranotasi dan unduhan MP4.
- **Ringkasan:** rata-rata jumlah orang, jumlah maksimum, dan status kepadatan yang paling sering muncul pada data yang dianalisis.
- **Log CSV:** nomor frame, waktu dalam detik, jumlah orang terdeteksi, dan klasifikasi kepadatan.

Untuk video, ringkasan dan grafik hanya menggunakan frame yang dianalisis, bukan frame yang dilewati.

## Setup dan menjalankan aplikasi

### Prasyarat

- Windows dengan Python dan Python Launcher (`py`) terpasang.
- File `app.py`, `requirements.txt`, dan `best.pt` tersedia di folder proyek. `best.pt` adalah bobot model yang dibutuhkan untuk deteksi.
- Koneksi internet diperlukan saat pertama kali memasang dependensi.

### Instalasi

Buka PowerShell pada folder proyek, lalu jalankan perintah berikut:

1. Pastikan Python tersedia:

   ```powershell
   py --version
   ```

2. Buat virtual environment:

   ```powershell
   py -m venv .venv
   ```

3. Pasang dependensi proyek menggunakan Python dari virtual environment:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

### Menjalankan

Dari folder proyek, jalankan:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit akan menampilkan alamat lokal di terminal; buka alamat tersebut di browser. Jika muncul pesan bahwa `best.pt` tidak ditemukan, letakkan file bobot tersebut di folder yang sama dengan `app.py`, lalu jalankan kembali aplikasi.

Setelah aplikasi terbuka, unggah gambar atau video, atur parameter bila diperlukan, lalu pilih **Mulai deteksi**. Untuk penggunaan berikutnya, cukup ulangi perintah pada bagian **Menjalankan**.

## Format media yang didukung

- **Gambar:** JPG, JPEG, PNG, BMP.
- **Video:** MP4, AVI, MOV, MKV.

## Hasil

<p align="center">
  <img src="./hasil_people_counting.jpg" width="800" alt="Contoh hasil deteksi dan klasifikasi kepadatan kerumunan">
</p>
