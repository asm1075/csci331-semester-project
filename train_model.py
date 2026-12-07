import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths to your dataset folders
TRAIN_CSV = os.path.join("sign_mnist_train", "sign_mnist_train.csv")
TEST_CSV = os.path.join("sign_mnist_test", "sign_mnist_test.csv")
MODEL_SAVE_PATH = "asl_cnn_model.h5"

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    y = df["label"].values
    X = df.drop("label", axis=1).values
    # Normalize pixel values to [0, 1] and reshape to 28x28x1 (grayscale)
    X = X.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    return X, y

def build_cnn():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(25, activation="softmax")  # Labels 0-24 (9 is unused)
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("Loading Sign Language MNIST dataset...")
    X_train, y_train = load_data(TRAIN_CSV)
    X_test, y_test = load_data(TEST_CSV)
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Data augmentation helps bridge the gap between MNIST and real webcam feeds
    datagen = ImageDataGenerator(
        rotation_range=12,
        zoom_range=0.12,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    datagen.fit(X_train)

    model = build_cnn()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2
        )
    ]

    print("Training CNN...")
    model.fit(
        datagen.flow(X_train, y_train, batch_size=64),
        epochs=20,
        validation_data=(X_test, y_test),
        callbacks=callbacks
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()