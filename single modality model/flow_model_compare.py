import os
import time
import logging
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, models
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

CURRENT_DIR = os.getcwd()
RESULTS_DIR = os.path.join(CURRENT_DIR, "flow_comparison_results")
MODEL_DIR = os.path.join(CURRENT_DIR, "flow_comparison_models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(RESULTS_DIR, "flow_comparison.log")),
        logging.StreamHandler(),
    ],
)


def load_flow_data(data_path):
    """Load flow data and encode labels."""
    if not os.path.exists(data_path):
        logging.error("Data file not found: %s", data_path)
        return None

    df = pd.read_csv(data_path)
    label_col = "Label" if "Label" in df.columns else "label" if "label" in df.columns else df.columns[-1]
    feature_cols = [col for col in df.columns if col != label_col]

    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = df[feature_cols].astype(np.float32).values
    y_raw = df[label_col].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    return {
        "X": X,
        "y": y,
        "feature_names": feature_cols,
        "label_encoder": label_encoder,
        "num_classes": len(label_encoder.classes_),
    }


def balance_data(X, y, label_encoder, benign_target_ratio=0.4):
    """Balance training data with undersampling and SMOTE."""
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    benign_id = next(
        (i for i, name in enumerate(label_encoder.classes_) if "BENIGN" in name.upper()),
        None,
    )
    if benign_id is None:
        return X, y

    counts = Counter(y)
    benign_count = counts[benign_id]
    non_benign_count = len(y) - benign_count
    target_benign = min(
        int((benign_target_ratio * non_benign_count) / (1 - benign_target_ratio)),
        benign_count,
    )

    if target_benign < benign_count:
        X, y = RandomUnderSampler(
            sampling_strategy={benign_id: target_benign},
            random_state=42,
        ).fit_resample(X, y)

    counts = Counter(y)
    sampling_strategy = {}
    for i, name in enumerate(label_encoder.classes_):
        if i == benign_id:
            continue
        current = counts.get(i, 0)
        target = 5000 if ("Sql Injection" in name or "XSS" in name) else 3000
        if current < target:
            sampling_strategy[i] = target

    if sampling_strategy:
        X, y = SMOTE(sampling_strategy=sampling_strategy, random_state=42).fit_resample(X, y)

    return X, y


def create_xgb_model():
    """Create XGBoost model."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


def create_rf_model():
    """Create Random Forest model."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


def create_mlp_model(input_dim, num_classes):
    """Create MLP model."""
    inputs = layers.Input(shape=(input_dim,))
    x = inputs

    for units, dropout in [
        (1024, 0.4),
        (768, 0.4),
        (512, 0.4),
        (384, 0.3),
        (256, 0.3),
        (128, 0.3),
        (64, 0.2),
        (32, 0.2),
    ]:
        x = layers.Dense(units, activation="relu", kernel_initializer="he_normal")(x)
        x = layers.BatchNormalization()(x)
        if units == 1024:
            x = layers.GaussianNoise(0.01)(x)
        x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="MLP")


def create_cnn2d_model(input_shape, num_classes):
    """Create 2D CNN model."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    for filters in [32, 64]:
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    for units, dropout in [(256, 0.5), (128, 0.3), (64, 0.3)]:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="CNN2D")


def reshape_to_2d(X, target_size=(9, 9)):
    """Reshape 1D features into 2D format."""
    n_samples, n_features = X.shape
    target_features = target_size[0] * target_size[1]

    if n_features < target_features:
        X = np.pad(X, [(0, 0), (0, target_features - n_features)], mode="constant")
    else:
        X = X[:, :target_features]

    return X.reshape(n_samples, target_size[0], target_size[1], 1)


def train_tree_model(model, X_train, y_train):
    """Train a tree-based model."""
    start = time.time()
    model.fit(X_train, y_train)
    return time.time() - start


def train_deep_model(model, X_train, y_train, X_val, y_val, epochs=10, batch_size=64):
    """Train a deep learning model."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callback_list = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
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


def evaluate_model(model, X_test, y_test, class_names, model_type="tree"):
    """Evaluate model performance."""
    start = time.time()

    if model_type == "tree":
        y_pred = model.predict(X_test)
    else:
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
    """Run training and evaluation pipeline."""
    data_path = "../data/final flow dataset/flow_data.csv"
    data = load_flow_data(data_path)
    if data is None:
        return

    X, y = data["X"], data["y"]
    label_encoder = data["label_encoder"]
    num_classes = data["num_classes"]
    input_dim = X.shape[1]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    if input("Balance data? (y/n): ").strip().lower() == "y":
        X_train, y_train = balance_data(X_train, y_train, label_encoder)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    target_size = next(((h, w) for h, w in [(8, 8), (9, 9), (10, 10), (11, 11), (12, 12)] if h * w >= input_dim), (12, 12))
    print(f"2D input size: {target_size[0]}x{target_size[1]}")

    models_to_compare = [
        {
            "name": "MLP",
            "type": "deep",
            "model": create_mlp_model(input_dim, num_classes),
            "use_scaled": True,
            "reshape": False,
        },
        {
            "name": "CNN2D",
            "type": "deep",
            "model": create_cnn2d_model((target_size[0], target_size[1], 1), num_classes),
            "use_scaled": True,
            "reshape": True,
        },
        {
            "name": "Random Forest",
            "type": "tree",
            "model": create_rf_model(),
            "use_scaled": False,
            "reshape": False,
        },
        {
            "name": "XGBoost",
            "type": "tree",
            "model": create_xgb_model(),
            "use_scaled": False,
            "reshape": False,
        },
    ]

    results = []
    class_names = label_encoder.classes_

    for config in models_to_compare:
        name = config["name"]
        print(f"\nTraining {name}...")

        X_train_used = X_train_scaled if config["use_scaled"] else X_train
        X_val_used = X_val_scaled if config["use_scaled"] else X_val
        X_test_used = X_test_scaled if config["use_scaled"] else X_test

        if config["reshape"]:
            X_train_used = reshape_to_2d(X_train_used, target_size)
            X_val_used = reshape_to_2d(X_val_used, target_size)
            X_test_used = reshape_to_2d(X_test_used, target_size)

        try:
            if config["type"] == "tree":
                train_time = train_tree_model(config["model"], X_train_used, y_train)
                metrics = evaluate_model(config["model"], X_test_used, y_test, class_names, "tree")
                joblib.dump(config["model"], os.path.join(MODEL_DIR, f"{name.replace(' ', '_')}.pkl"))
            else:
                train_time = train_deep_model(config["model"], X_train_used, y_train, X_val_used, y_val)
                metrics = evaluate_model(config["model"], X_test_used, y_test, class_names, "deep")
                config["model"].save(os.path.join(MODEL_DIR, f"{name.replace(' ', '_')}.h5"))

            print(metrics["report"])

            results.append(
                {
                    "Model": name,
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision_macro"],
                    "Recall": metrics["recall_macro"],
                    "Macro F1": metrics["f1_macro"],
                    "Weighted F1": metrics["f1_weighted"],
                    "Train Time (s)": train_time,
                    "Inference Time (s)": metrics["inference_time"],
                }
            )

        except Exception as e:
            logging.error("Failed to process %s: %s", name, e)

    if not results:
        return

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

    summary_df = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "flow_model_comparison.csv"), index=False)

    print("\nModel comparison:")
    print(summary_df.to_string(index=False))
    print(f"\nBest model: {summary_df.iloc[0]['Model']}")


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU devices available: {len(gpus)}")
    else:
        print("Using CPU")

    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted")