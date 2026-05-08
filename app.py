import os
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import tensorflow as tf

# Suppress log TensorFlow agar terminal lebih bersih
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
CORS(app)  # Izinkan request dari Laravel/Frontend

# ─── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Pastikan file .h5 kamu ada di dalam folder 'model'
MODEL_PATH = os.path.join(BASE_DIR, "model", "banana_cnn.h5")

IMG_SIZE   = (224, 224)
# URUTAN CLASSES (Harus sesuai urutan folder saat training)
CLASSES    = ["Overripe", "Ripe", "Rotten", "Unripe"] 
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# ─── LOAD MODEL ────────────────────────────────────────────────────────────────
model = None

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"File model tidak ditemukan di: {MODEL_PATH}")
        
        # Menggunakan tf.keras.models langsung lebih stabil di beberapa versi TF
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"✅ [SUCCESS] Model berhasil dimuat dari {MODEL_PATH}")
    return model

# ─── PREPROCESS ────────────────────────────────────────────────────────────────
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """Mengolah gambar agar siap dimasukkan ke model CNN."""
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0  # Normalisasi [0, 1]
    arr = np.expand_dims(arr, axis=0)               # Menjadi (1, 224, 224, 3)
    return arr

# ─── ROUTES ────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Cek apakah server dan model sudah siap."""
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "online", 
        "model_found": model_exists,
        "model_loaded": model is not None
    }), 200

@app.route("/predict", methods=["POST"])
def predict():
    # 1. Validasi Input Gambar
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Field 'image' tidak ditemukan"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "File belum dipilih"}), 400

    # 2. Proses Prediksi
    try:
        file_bytes = file.read()
        processed_img = preprocess_image(file_bytes)
        
        # Panggil model
        current_model = get_model()
        preds = current_model.predict(processed_img, verbose=0)[0]

        # Ambil hasil tertinggi
        idx = int(np.argmax(preds))
        label = CLASSES[idx]
        confidence = float(preds[idx])
        
        # Probabilitas lengkap untuk semua kelas
        all_probs = {cls: round(float(p), 4) for cls, p in zip(CLASSES, preds)}

        return jsonify({
            "success": True,
            "class": label,
            "confidence": round(confidence, 4),
            "probabilities": all_probs
        }), 200

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"success": False, "error": str(e)}), 500

# ─── RUN SERVER ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("--- Memulai Flask Server ---")
    # Load model sekali di awal saat server nyala
    try:
        get_model()
    except Exception as e:
        print(f"⚠️ [WARNING] Model gagal dimuat: {e}")

    # Jalankan Flask
    app.run(host="0.0.0.0", port=5000, debug=False)