# Klasifikasi Isyarat Tangan BISINDO (MediaPipe + KNN)

Proyek klasifikasi 11 huruf abjad statis BISINDO (**A, B, C, D, E, F, G, H, I, K, L**) berbasis koordinat sendi tangan menggunakan **MediaPipe Hands** dan **K-Nearest Neighbors (KNN)**. Huruf **J** tidak disertakan karena merupakan isyarat dinamis (memerlukan gerakan).

Sistem ini dirancang agar ringan dan bisa dijalankan langsung di laptop biasa tanpa GPU.

## Pembagian Kelas

| Jenis Isyarat | Huruf |
|---|---|
| Satu tangan | `C`, `E`, `I`, `L` |
| Dua tangan | `A`, `B`, `D`, `F`, `G`, `H`, `K` |

## Gambaran Fitur & Metode

1. **Deteksi Sendi:** `mediapipe` (`mp.solutions.hands`, `max_num_hands=2`) mengekstrak 21 titik sendi `(x, y, z)` per tangan.
2. **Normalisasi:** Koordinat tiap tangan digeser relatif terhadap pergelangan (landmark `0`) lalu dibagi jarak terjauh pada bidang `(x, y)` agar tahan pergeseran posisi dan jarak kamera.
3. **Vektor Fitur (128 dimensi):**
   - `f0..f62`: tangan pertama (paling kiri di gambar berdasarkan `x` pergelangan).
   - `f63..f125`: tangan kedua (diisi `0` untuk huruf satu tangan).
   - `f126..f127`: selisih posisi kedua pergelangan `(dx, dy)` dibagi skala rata-rata (diisi `0` untuk satu tangan).
4. **Klasifikasi:** `StandardScaler` + `KNeighborsClassifier`, dengan tuning `GridSearchCV` (5-fold `StratifiedKFold`) pada 80% data latih.

## Hasil Eksperimen

- **Dataset awal:** 1.368 foto `.jpg` (dikumpulkan mandiri oleh 12 partisipan).
- **Penyaringan kualitas deteksi:** 423 sampel bersih lolos ke `output/landmarks.csv` (639 foto gagal deteksi karena tangan terpotong/terlalu dekat, 306 foto jumlah tangannya tidak sesuai aturan kelas).
- **Split data:** 80% latih (338 sampel) / 20% uji (85 sampel) secara stratified (`random_state=42`).
- **Parameter terbaik (`GridSearchCV`):** `K = 1`, metrik `euclidean`, bobot `uniform`.
- **Akurasi Cross-Validation (5-fold):** `94,98%` (`0.9498`)
- **Akurasi Data Uji:** `94,12%` (`0.9412`) | **Macro Avg F1-Score:** `0.8629`

![Confusion Matrix BISINDO](output/confusion_matrix.png)

## Struktur Proyek

```text
pepol-bisindo/
  dataset/                  # Foto .jpg per kelas A..L (lokal, tidak di-upload)
  output/
    landmarks.csv           # 423 sampel x 128 fitur + label
    cv_results.csv          # Hasil perbandingan K = 1..15 dari GridSearchCV
    confusion_matrix.csv    # Matriks kebingungan 11x11
    confusion_matrix.png    # Heatmap confusion matrix
    knn_bisindo.joblib      # Model KNN final siap demo
    realtime_log.csv        # Log hasil prediksi per frame saat demo (otomatis dibuat)
  features.py               # Modul ekstraksi fitur 128 dimensi
  capture_dataset.py        # Pengambilan dataset langsung dari webcam
  extract_landmarks.py      # Ekstraksi & filter foto dataset menjadi CSV
  train_knn.py              # Pelatihan, tuning KNN, dan evaluasi
  generate_excel.py         # Generator lembar hitung manual Excel (opsional)
  realtime_demo.py          # Demo klasifikasi webcam real-time
  requirements.txt
```

## Cara Menjalankan

Disarankan menggunakan **Python 3.10 – 3.12** agar kompatibel dengan `mediapipe<0.10.30`.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Urutan pemakaian:

```powershell
# 1. Ambil foto dataset lewat webcam (SPASI = simpan, a = auto timer 3 detik, q = keluar)
python capture_dataset.py --label A --target 180 --interval 3.0

# 2. Ekstrak landmark dan filter jumlah tangan ke output/landmarks.csv
python extract_landmarks.py

# 3. Latih model KNN dan simpan hasil evaluasi ke folder output/
python train_knn.py

# 4. Jalankan demo real-time lewat webcam (tekan q untuk keluar; log ke output/realtime_log.csv)
python realtime_demo.py
```

## Catatan

- Tampilan webcam di `capture_dataset.py` dan `realtime_demo.py` tidak di-flip agar orientasi kiri-kanan tetap konsisten antara foto latih dan demo langsung.
- Setelah penyaringan ketat, jumlah sampel bersih kelas dua tangan (`A, B, F, K`) masih lebih sedikit dibanding kelas satu tangan, sehingga akurasi kelas tersebut masih bisa ditingkatkan dengan menambah foto yang pergelangan tangannya terlihat utuh.
