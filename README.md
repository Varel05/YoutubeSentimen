# 🎯 Analisis Sentimen Komentar YouTube menggunakan LSTM

Proyek ini melakukan analisis sentimen terhadap komentar dari video YouTube secara otomatis menggunakan model **Long Short-Term Memory (LSTM)**. Model dilatih menggunakan dataset komentar berlabel, lalu digunakan untuk memprediksi sentimen komentar baru yang diambil langsung dari YouTube Data API v3.

---

## 📌 Fitur Utama

- **Training Model LSTM** dari dataset komentar lokal (`.csv`)
- **Pengambilan komentar otomatis** via YouTube Data API v3
- **Prediksi sentimen** ke dalam 3 kelas: `Negatif`, `Netral`, `Positif`
- **Penyimpanan model** dan tokenizer untuk reuse tanpa perlu training ulang

---

## 🗂️ Struktur Folder

```
project/
│
├── data_training/
│   └── raw_comments.xlsx - Sheet1.csv   # Dataset training komentar berlabel
│
├── main.py                               # File utama program
├── lstm_sentiment_model.h5               # Model tersimpan (dibuat setelah training)
├── tokenizer.json                        # Tokenizer tersimpan (dibuat setelah training)
└── README.md
```

---

## ⚙️ Persyaratan Sistem

- Python 3.8+
- pip (package manager)

### Library yang Dibutuhkan

Instal semua dependensi dengan perintah berikut:

```bash
pip install pandas numpy requests scikit-learn tensorflow openpyxl
```

| Library | Kegunaan |
|---|---|
| `pandas` | Membaca dan memproses dataset CSV |
| `numpy` | Operasi numerik dan prediksi |
| `requests` | Mengambil data dari YouTube API |
| `scikit-learn` | Split data training dan validasi |
| `tensorflow` / `keras` | Membangun dan melatih model LSTM |
| `openpyxl` | Membaca file `.xlsx` (opsional) |

---

## 🚀 Cara Penggunaan

### 1. Persiapan Dataset Training

Siapkan file CSV di folder `data_training/` dengan nama:
```
raw_comments.xlsx - Sheet1.csv
```

File CSV harus memiliki **dua kolom** berikut:

| comment | label |
|---|---|
| "Video ini sangat membantu!" | 2 |
| "Biasa saja sih" | 1 |
| "Kontennya sangat buruk" | 0 |

Keterangan label:
- `0` → **Negatif**
- `1` → **Netral**
- `2` → **Positif**

---

### 2. Konfigurasi API dan Video YouTube

Buka file `main.py`, lalu ubah dua variabel berikut di bagian **KONFIGURASI GLOBAL**:

```python
API_KEY  = "MASUKKAN_API_KEY_YOUTUBE_ANDA_DISINI"
VIDEO_ID = "MASUKKAN_VIDEO_ID_YOUTUBE_DISINI"
```

**Cara mendapatkan YouTube Data API Key:**
1. Buka [Google Cloud Console](https://console.cloud.google.com/)
2. Buat project baru atau pilih project yang sudah ada
3. Aktifkan **YouTube Data API v3** di menu *Library*
4. Buka menu *Credentials* → klik **Create Credentials** → pilih **API Key**
5. Salin API Key yang dihasilkan

**Cara mendapatkan Video ID:**

Video ID adalah bagian dari URL YouTube setelah `?v=`.
Contoh: `https://www.youtube.com/watch?v=`**`dQw4w9WgXcQ`**
Maka Video ID-nya adalah `dQw4w9WgXcQ`.

---

### 3. Menjalankan Program

```bash
python main.py
```

Program akan otomatis:
1. Mengecek apakah model sudah ada
2. Jika **belum ada** → menjalankan training model dari dataset lokal
3. Jika **sudah ada** → langsung memuat model yang tersimpan
4. Mengambil 50 komentar terbaru dari video YouTube yang ditentukan
5. Menampilkan hasil prediksi sentimen di terminal

---

### 4. Contoh Output

```
--- Mengambil Komentar dari YouTube Video ID: dQw4w9WgXcQ ---
Berhasil mengambil 50 komentar. Memulai prediksi...

No   | Komentar YouTube Testing                          | Prediksi Sentimen
---------------------------------------------------------------------------
1    | Mantap banget videonya, sangat informatif!        | Positif
2    | Kurang jelas penjelasannya                        | Negatif
3    | Oke sih, lumayan                                  | Netral
...
```

---

## 🧠 Arsitektur Model LSTM

```
Input (Komentar Teks)
        ↓
Embedding Layer (10.000 kata → 64 dimensi)
        ↓
LSTM Layer (64 unit, dropout=0.2)
        ↓
Dense Layer (32 unit, aktivasi ReLU)
        ↓
Dropout (0.3)
        ↓
Output Layer (3 unit, aktivasi Softmax)
        ↓
Prediksi: Negatif / Netral / Positif
```

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Epochs | 5 |
| Batch Size | 32 |
| Max Vocabulary | 10.000 kata |
| Max Panjang Sequence | 100 token |

---

## 🔄 Alur Kerja Program

```
main.py dijalankan
        │
        ├─ Model ada? ──── YA ──→ Load model & tokenizer
        │                                │
        └─ TIDAK                         │
              │                          │
              ↓                          │
        Training LSTM              Ambil komentar YouTube (API)
              │                          │
              ↓                          ↓
        Simpan model & tokenizer   Preprocessing & Padding
                                         │
                                         ↓
                                   Prediksi Sentimen
                                         │
                                         ↓
                                   Tampilkan Hasil
```

---

## ❗ Catatan Penting

- Pastikan **kuota YouTube Data API** Anda mencukupi (default 10.000 unit/hari)
- Semakin banyak dan variatif data training, semakin akurat prediksi model
- Model yang sudah tersimpan (`lstm_sentiment_model.h5`) bisa digunakan ulang tanpa training ulang
- Untuk training ulang, hapus file `lstm_sentiment_model.h5` dan `tokenizer.json` terlebih dahulu

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan penelitian dan edukasi. Bebas digunakan dan dimodifikasi sesuai kebutuhan.