# Klasifikasi Isyarat Tangan BISINDO Berbasis Koordinat Sendi Menggunakan MediaPipe dan Algoritma KNN

Proyek skripsi untuk klasifikasi 11 huruf statis BISINDO (`A, B, C, D, E, F, G, H, I, K, L`, tanpa `J` karena `J` bersifat dinamis) berbasis webcam tanpa GPU.

- **Satu tangan:** `C, E, I, L`
- **Dua tangan:** `A, B, D, F, G, H, K`

## Struktur Folder

```text
pepol-bisindo/
  dataset/            # Subfolder A, B, C, D, E, F, G, H, I, K, L (foto .jpg)
  features.py         # Ekstraksi fitur 128 dimensi berbasis MediaPipe Hands
  capture_dataset.py  # Pengambilan dataset langsung dari webcam
  extract_landmarks.py# Ekstraksi landmark dari dataset/ ke landmarks.csv
  train_knn.py        # Pelatihan, GridSearchCV, evaluasi, dan ekspor model KNN
  realtime_demo.py    # Demo klasifikasi real-time lewat webcam
  requirements.txt    # Daftar dependensi Python
  README.md
```

## Persiapan Environment

Disarankan menggunakan **Python 3.10 hingga 3.12** agar kompatibel dengan `mediapipe` (`mp.solutions.hands`).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Urutan Langkah Penggunaan

### 1. Capture Dataset (`capture_dataset.py`)

Kumpulkan foto sendiri lewat webcam untuk masing-masing dari 11 huruf (`A, B, C, D, E, F, G, H, I, K, L`).

```powershell
python capture_dataset.py --label A --target 180 --cam 0
```

Kontrol saat pengambilan gambar:
- **SPASI**: Simpan 1 foto ke `dataset/<label>/<label>_<timestamp>.jpg`
- **a**: Aktifkan/matikan mode simpan otomatis tiap 0,3 detik
- **q**: Keluar

Catatan:
- Foto disimpan apa adanya tanpa landmark dan tanpa di-flip.
- Untuk huruf 2 tangan, sistem menampilkan peringatan merah dan menolak menyimpan jika belum terdeteksi 2 tangan.
- Untuk huruf 1 tangan, sistem menampilkan peringatan merah jika terdeteksi 2 tangan.

### 2. Ekstraksi Landmark (`extract_landmarks.py`)

Ekstrak seluruh foto `.jpg` di `dataset/<kelas>/` menjadi vektor fitur 128 dimensi (`label, f0..f127`) di `landmarks.csv`.

```powershell
python extract_landmarks.py
```

Foto yang tangannya tidak terdeteksi oleh MediaPipe akan dilewati dan jumlahnya dilaporkan per kelas.

### 3. Pelatihan & Evaluasi KNN (`train_knn.py`)

Melakukan split 80/20 stratified, pencarian hyperparameter `GridSearchCV` (5-fold `StratifiedKFold`) pada data latih, evaluasi pada data uji, menyimpan `confusion_matrix.csv` dan `confusion_matrix.png`, lalu melatih ulang model terbaik pada seluruh data ke `knn_bisindo.joblib`.

```powershell
python train_knn.py
```

### 4. Demo Real-Time (`realtime_demo.py`)

Menjalankan klasifikasi per frame dari webcam dengan voting mayoritas 7 frame terakhir, visualisasi landmark, dan tampilan FPS.

```powershell
python realtime_demo.py
```

Tekan **q** untuk keluar dari jendela demo.
