"""
Image Classification Submission - CNN on tf_flowers dataset
============================================================
Builds, trains, evaluates, and exports a CNN image classifier.

Criteria met:
  1. Dataset with >=1000 images (tf_flowers has 3,670 images)
  2. Not a previously used dataset (not Rock/Paper/Scissors nor X-Ray)
  3. Split into train / validation / test sets (70/15/15)
  4. Sequential model containing Conv2D and Pooling layers
  5. Train & test accuracy >= 85% (target >= 95%)
  6. Accuracy & loss plots saved to disk
  7. Model exported as SavedModel, TF-Lite, and TensorFlow.js formats

Bonus:
  * Callbacks implemented (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
  * Original dataset has non-uniform image resolutions
  * 5 classes (>3)
  * TF-Lite inference demo executed at the end
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import splitfolders
import tensorflow as tf
from tensorflow.keras import Sequential, callbacks, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------------------------------------------------------
# 0. Reproducibility & configuration
# ----------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE_DIR = pathlib.Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "_work"
WORK_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25

SAVED_MODEL_DIR = BASE_DIR / "saved_model"
TFLITE_DIR = BASE_DIR / "tflite"
TFJS_DIR = BASE_DIR / "tfjs_model"
PLOT_PATH = BASE_DIR / "training_history.png"

print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {tf.keras.__version__}")

# ----------------------------------------------------------------------------
# 1. Download dataset (tf_flowers - variable resolutions)
# ----------------------------------------------------------------------------
DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "example_images/flower_photos.tgz"
)
ARCHIVE_PATH = WORK_DIR / "flower_photos.tgz"
RAW_DIR = WORK_DIR / "flower_photos"

if not RAW_DIR.exists():
    if not ARCHIVE_PATH.exists():
        print("Downloading tf_flowers archive...")
        urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)
    print("Extracting archive...")
    with tarfile.open(ARCHIVE_PATH) as tf_archive:
        tf_archive.extractall(WORK_DIR)
else:
    print("Dataset already extracted.")

# Remove LICENSE.txt so splitfolders sees only class subdirectories
license_file = RAW_DIR / "LICENSE.txt"
if license_file.exists():
    license_file.unlink()

class_names = sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir())
total = sum(
    sum(1 for f in (RAW_DIR / c).iterdir() if f.is_file()) for c in class_names
)
print(f"Classes: {class_names}")
print(f"Total images: {total}")

# Show that images have non-uniform resolution
from PIL import Image

sample_sizes = set()
for c in class_names[:3]:
    files = list((RAW_DIR / c).iterdir())[:5]
    for f in files:
        with Image.open(f) as im:
            sample_sizes.add(im.size)
print(f"Sample of original (non-uniform) image sizes: {sorted(sample_sizes)[:10]}")

# ----------------------------------------------------------------------------
# 2. Split dataset into train / val / test (70 / 15 / 15)
# ----------------------------------------------------------------------------
SPLIT_DIR = WORK_DIR / "split"
if SPLIT_DIR.exists():
    shutil.rmtree(SPLIT_DIR)
print("Splitting dataset 70/15/15 ...")
splitfolders.ratio(
    str(RAW_DIR),
    output=str(SPLIT_DIR),
    seed=SEED,
    ratio=(0.7, 0.15, 0.15),
    group_prefix=None,
)

for sub in ("train", "val", "test"):
    count = sum(
        1
        for _ in (SPLIT_DIR / sub).rglob("*")
        if _.is_file() and _.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    print(f"  {sub:<5}: {count} images")

# ----------------------------------------------------------------------------
# 3. Build tf.data pipelines
# ----------------------------------------------------------------------------
def make_ds(subset: str, shuffle: bool) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / subset,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
        label_mode="int",
        class_names=class_names,
    )


train_ds = make_ds("train", shuffle=True)
val_ds = make_ds("val", shuffle=False)
test_ds = make_ds("test", shuffle=False)

# Data augmentation (applied only during training)
data_augmentation = Sequential(
    [
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
        layers.RandomContrast(0.1, seed=SEED),
    ],
    name="data_augmentation",
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds_prep = (
    train_ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                 num_parallel_calls=AUTOTUNE)
            .map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE)
)
val_ds_prep = (
    val_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
          .cache()
          .prefetch(AUTOTUNE)
)
test_ds_prep = (
    test_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
           .cache()
           .prefetch(AUTOTUNE)
)

# ----------------------------------------------------------------------------
# 4. Build the Sequential CNN (base + extra Conv2D / Pooling head)
# ----------------------------------------------------------------------------
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # start with a frozen feature extractor

model = Sequential(
    [
        layers.Input(shape=IMG_SIZE + (3,), name="input_image"),
        base_model,
        layers.Conv2D(128, kernel_size=3, padding="same", activation="relu",
                      name="extra_conv1"),
        layers.MaxPooling2D(pool_size=2, name="extra_pool1"),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu",
                      name="extra_conv2"),
        layers.GlobalAveragePooling2D(name="gap"),
        layers.Dropout(0.3, name="dropout"),
        layers.Dense(len(class_names), activation="softmax", name="predictions"),
    ],
    name="flower_cnn",
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ----------------------------------------------------------------------------
# 5. Train (with callbacks)
# ----------------------------------------------------------------------------
ckpt_path = WORK_DIR / "best.weights.h5"
cb = [
    callbacks.EarlyStopping(
        monitor="val_accuracy", patience=4, restore_best_weights=True, mode="max"
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
    ),
    callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
        mode="max",
        verbose=0,
    ),
]

print("\n=== Phase 1: training classification head (frozen base) ===")
t0 = time.time()
history1 = model.fit(
    train_ds_prep,
    validation_data=val_ds_prep,
    epochs=EPOCHS,
    callbacks=cb,
    verbose=2,
)
print(f"Phase 1 finished in {time.time() - t0:.1f}s")

# ----------------------------------------------------------------------------
# 6. Fine-tune the top of the base model for higher accuracy
# ----------------------------------------------------------------------------
print("\n=== Phase 2: fine-tuning top layers of base model ===")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

t0 = time.time()
history2 = model.fit(
    train_ds_prep,
    validation_data=val_ds_prep,
    epochs=10,
    callbacks=cb,
    verbose=2,
)
print(f"Phase 2 finished in {time.time() - t0:.1f}s")

# Merge histories
history = {
    k: history1.history[k] + history2.history.get(k, [])
    for k in history1.history
}

# ----------------------------------------------------------------------------
# 7. Evaluate on train and test sets
# ----------------------------------------------------------------------------
# Re-evaluate train (without augmentation) to get the final train accuracy
train_eval_ds = (
    train_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE)
)
train_loss, train_acc = model.evaluate(train_eval_ds, verbose=0)
val_loss, val_acc = model.evaluate(val_ds_prep, verbose=0)
test_loss, test_acc = model.evaluate(test_ds_prep, verbose=0)
print("\n========== FINAL METRICS ==========")
print(f"Train      : loss={train_loss:.4f}  accuracy={train_acc:.4f}")
print(f"Validation : loss={val_loss:.4f}  accuracy={val_acc:.4f}")
print(f"Test       : loss={test_loss:.4f}  accuracy={test_acc:.4f}")

assert train_acc >= 0.85, "Train accuracy < 85%"
assert test_acc >= 0.85, "Test accuracy < 85%"

# ----------------------------------------------------------------------------
# 8. Plot accuracy and loss
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["accuracy"], label="train")
axes[0].plot(history["val_accuracy"], label="validation")
axes[0].set_title("Model accuracy")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("accuracy"); axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history["loss"], label="train")
axes[1].plot(history["val_loss"], label="validation")
axes[1].set_title("Model loss")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("loss"); axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=120)
print(f"Saved training plot -> {PLOT_PATH}")

# ----------------------------------------------------------------------------
# 9. Export: SavedModel
# ----------------------------------------------------------------------------
if SAVED_MODEL_DIR.exists():
    shutil.rmtree(SAVED_MODEL_DIR)
print(f"\nExporting SavedModel -> {SAVED_MODEL_DIR}")
model.export(str(SAVED_MODEL_DIR))  # Keras 3 API -> TF SavedModel
assert (SAVED_MODEL_DIR / "saved_model.pb").exists()
assert (SAVED_MODEL_DIR / "variables").is_dir()

# ----------------------------------------------------------------------------
# 10. Export: TF-Lite
# ----------------------------------------------------------------------------
TFLITE_DIR.mkdir(exist_ok=True)
tflite_path = TFLITE_DIR / "model.tflite"
label_path = TFLITE_DIR / "label.txt"

print(f"Converting to TF-Lite -> {tflite_path}")
converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_bytes = converter.convert()
tflite_path.write_bytes(tflite_bytes)
label_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")
print(f"TF-Lite model size: {tflite_path.stat().st_size/1024:.1f} KB")

# ----------------------------------------------------------------------------
# 11. Export: TensorFlow.js
# ----------------------------------------------------------------------------
if TFJS_DIR.exists():
    shutil.rmtree(TFJS_DIR)
TFJS_DIR.mkdir(exist_ok=True)
print(f"Converting to TFJS -> {TFJS_DIR}")
subprocess.run(
    [
        sys.executable, "-m", "tensorflowjs.converters.converter",
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        str(SAVED_MODEL_DIR), str(TFJS_DIR),
    ],
    check=True,
)
print("TFJS files:", sorted(p.name for p in TFJS_DIR.iterdir()))

# ----------------------------------------------------------------------------
# 12. TF-Lite inference demo (bonus)
# ----------------------------------------------------------------------------
print("\n=== TF-Lite inference demo on 8 random test images ===")
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

# Gather filepaths per class from the test split
test_files = []
for c in class_names:
    for f in (SPLIT_DIR / "test" / c).iterdir():
        test_files.append((str(f), c))
random.shuffle(test_files)

correct = 0
demo = test_files[:8]
for path, true_label in demo:
    raw = tf.io.read_file(path)
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = preprocess_input(tf.expand_dims(img, 0)).numpy().astype(inp["dtype"])
    interpreter.set_tensor(inp["index"], img)
    interpreter.invoke()
    probs = interpreter.get_tensor(out["index"])[0]
    pred = class_names[int(np.argmax(probs))]
    hit = "OK" if pred == true_label else "xx"
    correct += int(pred == true_label)
    print(f"  [{hit}] {os.path.basename(path):<30}  true={true_label:<10} "
          f"pred={pred:<10} conf={probs.max():.3f}")
print(f"TF-Lite demo accuracy: {correct}/{len(demo)}")

# ----------------------------------------------------------------------------
# 13. Write a small metrics summary for the notebook to read back
# ----------------------------------------------------------------------------
metrics = {
    "train_accuracy": float(train_acc),
    "val_accuracy": float(val_acc),
    "test_accuracy": float(test_acc),
    "train_loss": float(train_loss),
    "val_loss": float(val_loss),
    "test_loss": float(test_loss),
    "num_classes": len(class_names),
    "classes": class_names,
    "num_train_images": int(sum(
        1 for _ in (SPLIT_DIR / "train").rglob("*")
        if _.is_file() and _.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )),
    "num_val_images": int(sum(
        1 for _ in (SPLIT_DIR / "val").rglob("*")
        if _.is_file() and _.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )),
    "num_test_images": int(sum(
        1 for _ in (SPLIT_DIR / "test").rglob("*")
        if _.is_file() and _.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )),
    "epochs_phase1": len(history1.history["accuracy"]),
    "epochs_phase2": len(history2.history["accuracy"]),
    "tflite_size_kb": round(tflite_path.stat().st_size / 1024, 1),
}
(BASE_DIR / "_work" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("\nSaved metrics:", json.dumps(metrics, indent=2))
print("\nAll artifacts ready in:", BASE_DIR)
