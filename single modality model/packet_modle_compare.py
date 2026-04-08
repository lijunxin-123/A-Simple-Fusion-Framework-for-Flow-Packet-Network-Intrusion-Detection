import os
import time
import logging
import warnings

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

CURRENT_DIR = os.getcwd()
RESULTS_DIR = os.path.join(CURRENT_DIR, "p_model_comparison_results")
MODEL_DIR = os.path.join(CURRENT_DIR, "p_model_comparison_models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def reshape_to_2d(X, size=39):
    """Pad or truncate features and reshape to 2D."""
    target_features = size * size
    if X.shape[1] < target_features:
        X = np.pad(X, [(0, 0), (0, target_features - X.shape[1])], mode="constant")
    else:
        X = X[:, :target_features]
    return X.reshape(X.shape[0], size, size, 1)


def load_data(data_path):
    """Load packet data and prepare features and labels."""
    if not os.path.exists(data_path):
        logging.error("Data file not found: %s", data_path)
        return None

    df = pd.read_csv(data_path)

    label_col = "Label" if "Label" in df.columns else "label" if "label" in df.columns else None
    if label_col is None:
        logging.error("Label column not found")
        return None

    feature_cols = [col for col in df.columns if col.startswith("payload_byte_")]
    for col in ["ttl", "total_len"]:
        if col in df.columns:
            feature_cols.append(col)

    protocol_encoder = None
    if "protocol" in df.columns:
        protocol_encoder = LabelEncoder()
        df["protocol_encoded"] = protocol_encoder.fit_transform(df["protocol"].astype(str))
        feature_cols.append("protocol_encoded")

    X = df[feature_cols].astype(np.float32).values
    y_raw = df[label_col].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    return {
        "X": X,
        "y": y,
        "label_encoder": label_encoder,
        "protocol_encoder": protocol_encoder,
        "num_classes": len(label_encoder.classes_),
    }


def create_cnn2d_model(num_classes, input_shape=(39, 39, 1)):
    """Create a 2D CNN model."""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs)


def train_model(model, X_train, y_train, X_val, y_val, epochs=10, batch_size=64):
    """Train a deep learning model."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callback_list = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]

    start = time.time()
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callback_list,
        verbose=1,
    )
    return time.time() - start


def evaluate_model(model, X_test, y_test, class_names):
    """Evaluate model performance."""
    start = time.time()
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    inference_time = time.time() - start

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "inference_time": inference_time,
        "report": classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
    }
    return metrics


def main():
    data_path = "../data/final packet dataset/packet_data.csv"
    data = load_data(data_path)
    if data is None:
        return

    X, y = data["X"], data["y"]
    label_encoder = data["label_encoder"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    if data["protocol_encoder"] is not None:
        joblib.dump(data["protocol_encoder"], os.path.join(MODEL_DIR, "protocol_encoder.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

    X_train = reshape_to_2d(X_train)
    X_val = reshape_to_2d(X_val)
    X_test = reshape_to_2d(X_test)

    model = create_cnn2d_model(data["num_classes"])
    train_time = train_model(model, X_train, y_train, X_val, y_val)
    metrics = evaluate_model(model, X_test, y_test, label_encoder.classes_)

    model.save(os.path.join(MODEL_DIR, "CNN_2D.h5"))

    results = pd.DataFrame(
        [
            {
                "Model": "CNN (2D)",
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision_macro"],
                "Recall": metrics["recall_macro"],
                "Macro F1": metrics["f1_macro"],
                "Weighted F1": metrics["f1_weighted"],
                "Train Time (s)": train_time,
                "Inference Time (s)": metrics["inference_time"],
            }
        ]
    )
    results.to_csv(os.path.join(RESULTS_DIR, "model_comparison_results.csv"), index=False)

    print(metrics["report"])
    print(results.to_string(index=False))


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU devices available: {len(gpus)}")
    else:
        print("Using CPU")

    main()