"""
train_cnn.py – Train a CNN on the Banana Ripeness dataset and export .h5

Dataset structure expected (after downloading from Kaggle):
  dataset/
    Overripe/  *.jpg ...
    Ripe/      *.jpg ...
    Rotten/    *.jpg ...
    Unripe/    *.jpg ...

Usage:
  python train_cnn.py --data_dir ./dataset --output model/banana_cnn.h5
"""

import argparse
import os
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="dataset", help="Root folder with class sub-folders")
parser.add_argument("--output",   default="model/banana_cnn.h5")
parser.add_argument("--epochs",   type=int, default=30)
parser.add_argument("--batch",    type=int, default=32)
parser.add_argument("--img_size", type=int, default=224)
args = parser.parse_args()

IMG_SIZE  = (args.img_size, args.img_size)
BATCH     = args.batch
DATA_DIR  = pathlib.Path(args.data_dir)
OUTPUT    = args.output

os.makedirs(os.path.dirname(OUTPUT) or ".", exist_ok=True)

# ── DATASET ────────────────────────────────────────────────────────────────────
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="categorical",
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="categorical",
)

class_names = train_ds.class_names
print("Classes:", class_names)

# Normalise + prefetch
normalization = layers.Rescaling(1.0 / 255)
train_ds = train_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.map(lambda x, y: (normalization(x), y)).prefetch(tf.data.AUTOTUNE)

# ── MODEL (MobileNetV2 transfer learning) ──────────────────────────────────────
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # freeze backbone first

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255)  # undo rescaling for base
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── PHASE 1: train head ────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.5, patience=3),
    ModelCheckpoint(OUTPUT, save_best_only=True),
]

history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

# ── PHASE 2: fine-tune top layers ──────────────────────────────────────────────
base_model.trainable = True
# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks,
)

# Final save
model.save(OUTPUT)
print(f"\n✅ Model saved to {OUTPUT}")
print("Class order:", class_names)
print("→ Update CLASSES in app.py to match this order!")
