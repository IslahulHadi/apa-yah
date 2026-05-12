# Submission Proyek Klasifikasi Gambar

Klasifikasi 5 jenis bunga (*daisy, dandelion, roses, sunflowers, tulips*)
menggunakan Convolutional Neural Network dengan dataset
[`tf_flowers`](https://www.tensorflow.org/datasets/catalog/tf_flowers)
(3.670 gambar, resolusi tidak seragam).

## Struktur direktori

```
submission/
├── tfjs_model/
│   ├── group1-shard1of4.bin
│   ├── group1-shard2of4.bin
│   ├── group1-shard3of4.bin
│   ├── group1-shard4of4.bin
│   └── model.json
├── tflite/
│   ├── model.tflite
│   └── label.txt
├── saved_model/
│   ├── saved_model.pb
│   ├── fingerprint.pb
│   ├── assets/
│   └── variables/
├── notebook.ipynb
├── training_history.png
├── README.md
└── requirements.txt
```

> Catatan: file biner TFJS dipecah menjadi 4 shard karena bobot model > 4 MB.
> Ini adalah perilaku default (dan disarankan) dari `tensorflowjs_converter`
> untuk streaming yang lebih efisien di browser.

## Pemenuhan kriteria

| # | Kriteria | Pemenuhan |
|---|----------|-----------|
| 1 | Dataset >= 1.000 gambar | **3.670 gambar** |
| 2 | Bukan dataset terlarang (RPS/X-Ray) | Dataset `tf_flowers` (bunga) |
| 3 | Split Train / Val / Test | **70 / 15 / 15** (2.567 / 547 / 556) |
| 4 | `Sequential` + `Conv2D` + Pooling | Lihat sel "Arsitektur model" pada notebook |
| 5 | Akurasi Train & Test >= 85% | Train **94.16%**, Test **89.21%** |
| 6 | Plot akurasi & loss | `training_history.png` dan sel plot pada notebook |
| 7 | Simpan SavedModel, TF-Lite, TFJS | Lihat `saved_model/`, `tflite/`, `tfjs_model/` |

### Saran tambahan yang juga diimplementasikan

- **Callback**: `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`.
- **Resolusi asli tidak seragam**: contoh ukuran asli termasuk `240x240`,
  `320x213`, `500x333`, dsb.
- **Lebih dari 3 kelas**: terdapat **5 kelas**.
- **Inferensi dengan TF-Lite**: sel terakhir notebook menjalankan inferensi
  pada 8 gambar acak dari test set (8/8 benar).

## Arsitektur singkat

Feature extractor MobileNetV2 (frozen pada fase 1, lalu 30 layer teratas
di-unfreeze pada fase 2) diikuti head klasifikasi custom:

```
Input (224, 224, 3)
MobileNetV2 (ImageNet, weights frozen -> partial unfreeze)
Conv2D(128, 3x3, relu)
MaxPooling2D(2x2)
Conv2D(64, 3x3, relu)
GlobalAveragePooling2D
Dropout(0.3)
Dense(5, softmax)
```

Total params: 3.806.789 (~14.5 MB).

## Cara menjalankan ulang

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Atau jalankan skrip end-to-end yang menghasilkan semua artefak:

```bash
python train.py
```

Notebook sudah di-*execute* lebih dulu, jadi reviewer dapat langsung melihat
output (log training, model summary, plot, hasil evaluasi, dan hasil
inferensi TF-Lite) tanpa perlu mengeksekusi ulang sel-selnya.

## Hasil akhir

| Split | Loss | Accuracy |
|-------|-----:|---------:|
| Train | 0.1729 | **94.16%** |
| Validation | 0.4775 | 86.29% |
| Test | 0.3435 | **89.21%** |
