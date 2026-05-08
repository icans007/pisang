# 🍌 Banana Scan — Flask CNN API

API klasifikasi kematangan pisang menggunakan CNN (.h5) dengan Flask, terintegrasi ke Laravel.

---

## Struktur File

```
banana_api/
├── app.py                     ← Flask API utama
├── requirements.txt
├── train_cnn.py               ← Script training model CNN
├── model/
│   └── banana_cnn.h5          ← Letakkan model .h5 di sini
└── laravel/
    ├── BananaScanService.php  ← Service class untuk Laravel
    └── BananaScanController.php
```

---

## 1. Setup Flask API

### Install dependencies
```bash
pip install -r requirements.txt
```

### Jalankan server
```bash
python app.py
# Server berjalan di http://0.0.0.0:5000
```

### Production (gunakan Gunicorn)
```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

---

## 2. Training Model (jika belum punya .h5)

### Download dataset dari Kaggle
```
https://www.kaggle.com/datasets/shahriar26s/banana-ripeness-classification-dataset
```

Ekstrak sehingga strukturnya:
```
dataset/
  Overripe/ *.jpg
  Ripe/     *.jpg
  Rotten/   *.jpg
  Unripe/   *.jpg
```

### Jalankan training
```bash
python train_cnn.py --data_dir ./dataset --output model/banana_cnn.h5
```

> **Penting:** Setelah training, perhatikan urutan `class_names` yang dicetak di terminal.
> Sesuaikan variabel `CLASSES` di `app.py` agar urutannya sama persis.

---

## 3. Endpoint API

### `GET /health`
Cek apakah server berjalan.
```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`
Upload gambar pisang untuk diklasifikasi.

**Request:** `multipart/form-data`, field name: `image`  
**Supported:** JPEG, PNG, WEBP, max 10 MB

**Response:**
```json
{
  "success": true,
  "class": "Ripe",
  "confidence": 0.9712,
  "probabilities": {
    "Overripe": 0.0102,
    "Ripe":     0.9712,
    "Rotten":   0.0081,
    "Unripe":   0.0105
  }
}
```

---

## 4. Integrasi Laravel

### a. Copy file service & controller
```
app/Services/BananaScanService.php
app/Http/Controllers/BananaScanController.php
```

### b. Tambahkan ke `.env`
```env
BANANA_API_URL=http://127.0.0.1:5000
```

### c. Tambahkan ke `config/services.php`
```php
'banana_api' => [
    'url' => env('BANANA_API_URL', 'http://127.0.0.1:5000'),
],
```

### d. Daftarkan route di `routes/api.php`
```php
use App\Http\Controllers\BananaScanController;

Route::post('/banana/scan', [BananaScanController::class, 'scan']);
```

### e. Contoh fetch dari frontend (JavaScript)
```javascript
const formData = new FormData();
formData.append('image', fileInput.files[0]);

const res = await fetch('/api/banana/scan', {
    method: 'POST',
    body: formData,
    headers: { 'X-CSRF-TOKEN': document.querySelector('meta[name="csrf-token"]').content },
});
const data = await res.json();
console.log(data.class, data.confidence);
```

---

## Kelas yang Didukung

| Kelas     | Deskripsi              |
|-----------|------------------------|
| Unripe    | Pisang belum matang    |
| Ripe      | Pisang matang sempurna |
| Overripe  | Pisang terlalu matang  |
| Rotten    | Pisang busuk           |
