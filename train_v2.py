"""Skrip pelatihan CNN v2 pada dataset gabungan (butir tunggal + tumpukan sintetis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Rice_Dataset_Combined"
MODEL_OUT = BASE_DIR / "Model_Klasifikasi_Beras_v2.h5"
CLASSES_OUT = BASE_DIR / "nama_kelas.npy"

IMG_SIZE = (100, 100)
BATCH_SIZE = 64
EPOCHS = 10


def build_cnn(num_classes: int = 5) -> Sequential:
    model = Sequential([
        Input(shape=(100, 100, 3)),
        Conv2D(32, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        GlobalAveragePooling2D(),

        Dense(96, activation="relu"),
        Dropout(0.35),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset gabungan belum ada: {DATA_DIR}")

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=30,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.8, 1.2),
        validation_split=0.2,
    )
    val_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
    )

    train_data = train_gen.flow_from_directory(
        str(DATA_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )
    val_data = val_gen.flow_from_directory(
        str(DATA_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    np.save(str(CLASSES_OUT), train_data.class_indices)

    model = build_cnn(num_classes=len(train_data.class_indices))
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    print("Mulai melatih Model CNN v2 (butir tunggal + tumpukan sintetis)...")
    history = model.fit(
        train_data,
        epochs=EPOCHS,
        validation_data=val_data,
        callbacks=callbacks,
    )

    model.save(str(MODEL_OUT))
    best_val = max(history.history["val_accuracy"]) * 100.0
    print(f"\nSelesai! Model disimpan ke {MODEL_OUT.name} (Best val_accuracy: {best_val:.2f}%)")


if __name__ == "__main__":
    main()
