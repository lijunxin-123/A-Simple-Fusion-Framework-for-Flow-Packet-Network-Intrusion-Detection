import os
import logging
import warnings
import random
from collections import Counter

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
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

CURRENT_DIR = os.getcwd()
RESULTS_DIR = os.path.join(CURRENT_DIR, "end2end_results")
MODEL_DIR = os.path.join(CURRENT_DIR, "end2end_models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_raw_data():
    packet_path = "data/final packet dataset/packet_data.csv"
    flow_path = "data/final flow dataset/flow_data.csv"

    if not os.path.exists(packet_path) or not os.path.exists(flow_path):
        logging.error("Input data file not found")
        return None

    packet_df = pd.read_csv(packet_path)
    flow_df = pd.read_csv(flow_path)

    if "Label" in packet_df.columns:
        y_raw = packet_df["Label"].values
    elif "label" in packet_df.columns:
        y_raw = packet_df["label"].values
    elif "Label" in flow_df.columns:
        y_raw = flow_df["Label"].values
    elif "label" in flow_df.columns:
        y_raw = flow_df["label"].values
    else:
        logging.error("Label column not found")
        return None

    return packet_df, flow_df, y_raw


def fit_packet_preprocessor(df, keep_bytes=1500):
    payload_cols = [c for c in df.columns if c.startswith("payload_byte_")][:keep_bytes]
    header_cols = ["ttl", "total_len"]

    if "protocol" not in df.columns:
        raise ValueError("Packet data must contain 'protocol'")

    required_cols = payload_cols + header_cols
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing packet columns: {missing_cols[:10]}")

    protocol_encoder = LabelEncoder()
    protocol_encoder.fit(df["protocol"].astype(str))

    temp = df.copy()
    temp["protocol_encoded"] = protocol_encoder.transform(temp["protocol"].astype(str))

    feature_cols = payload_cols + header_cols + ["protocol_encoded"]
    X = temp[feature_cols].astype(np.float32).values

    scaler = StandardScaler()
    scaler.fit(X)

    target_side = 39 if keep_bytes > 1000 else 35 if keep_bytes > 800 else 32 if keep_bytes > 500 else 23
    target_size = target_side * target_side
    pad_size = max(0, target_size - X.shape[1])

    return {
        "payload_cols": payload_cols,
        "header_cols": header_cols,
        "feature_cols": feature_cols,
        "protocol_encoder": protocol_encoder,
        "scaler": scaler,
        "height": target_side,
        "width": target_side,
        "pad_size": pad_size,
    }


def transform_packet_data(df, preproc):
    if "protocol" not in df.columns:
        raise ValueError("Packet data must contain 'protocol'")

    required_cols = preproc["payload_cols"] + preproc["header_cols"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing packet columns: {missing_cols[:10]}")

    temp = df.copy()
    protocol_encoder = preproc["protocol_encoder"]
    known = set(protocol_encoder.classes_)
    fallback = protocol_encoder.classes_[0]
    protocols = temp["protocol"].astype(str).where(temp["protocol"].astype(str).isin(known), fallback)
    temp["protocol_encoded"] = protocol_encoder.transform(protocols)

    X = temp[preproc["feature_cols"]].astype(np.float32).values
    X = preproc["scaler"].transform(X)

    if preproc["pad_size"] > 0:
        X = np.pad(X, [(0, 0), (0, preproc["pad_size"])], mode="constant")

    return X.reshape(-1, preproc["height"], preproc["width"], 1)


def fit_flow_preprocessor(df):
    label_cols = [c for c in ["Label", "label"] if c in df.columns]
    feat_df = df.drop(columns=label_cols) if label_cols else df.copy()
    feat_df = feat_df.select_dtypes(include=[np.number])

    if feat_df.empty:
        raise ValueError("Flow data contains no numeric features")

    scaler = StandardScaler()
    scaler.fit(feat_df.astype(np.float32).values)

    return {"numeric_columns": feat_df.columns.tolist(), "scaler": scaler}


def transform_flow_data(df, preproc):
    label_cols = [c for c in ["Label", "label"] if c in df.columns]
    feat_df = df.drop(columns=label_cols) if label_cols else df.copy()
    feat_df = feat_df.reindex(columns=preproc["numeric_columns"], fill_value=0)

    X = feat_df.astype(np.float32).values
    X = preproc["scaler"].transform(X)

    target_features = 81
    if X.shape[1] < target_features:
        X = np.pad(X, [(0, 0), (0, target_features - X.shape[1])], mode="constant")
    else:
        X = X[:, :target_features]

    return X.reshape(-1, 9, 9, 1)


def create_packet_only_model(input_shape, num_classes):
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
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="PacketOnlyCNN")


def create_flow_only_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="FlowOnlyCNN")


def create_multimodal_model(packet_input_shape, flow_input_shape, num_classes):
    packet_input = layers.Input(shape=packet_input_shape, name="packet_input")
    flow_input = layers.Input(shape=flow_input_shape, name="flow_input")

    p = layers.Conv2D(32, 3, activation="relu", padding="same")(packet_input)
    p = layers.BatchNormalization()(p)
    p = layers.MaxPooling2D(2)(p)
    p = layers.Dropout(0.25)(p)

    p = layers.Conv2D(64, 3, activation="relu", padding="same")(p)
    p = layers.BatchNormalization()(p)
    p = layers.MaxPooling2D(2)(p)
    p = layers.Dropout(0.25)(p)

    p = layers.Conv2D(128, 3, activation="relu", padding="same")(p)
    p = layers.BatchNormalization()(p)
    p = layers.MaxPooling2D(2)(p)
    p = layers.Dropout(0.25)(p)
    p = layers.GlobalAveragePooling2D()(p)
    p = layers.Dense(64, activation="relu")(p)

    f = layers.Conv2D(32, 3, activation="relu", padding="same")(flow_input)
    f = layers.BatchNormalization()(f)
    f = layers.Conv2D(32, 3, activation="relu", padding="same")(f)
    f = layers.BatchNormalization()(f)
    f = layers.MaxPooling2D(2)(f)
    f = layers.Dropout(0.25)(f)

    f = layers.Conv2D(64, 3, activation="relu", padding="same")(f)
    f = layers.BatchNormalization()(f)
    f = layers.Conv2D(64, 3, activation="relu", padding="same")(f)
    f = layers.BatchNormalization()(f)
    f = layers.MaxPooling2D(2)(f)
    f = layers.Dropout(0.25)(f)
    f = layers.GlobalAveragePooling2D()(f)
    f = layers.Dense(64, activation="relu")(f)

    x = layers.Concatenate()([p, f])
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model([packet_input, flow_input], outputs, name="MultimodalCNN")


def balance_training_data(
    X_packet,
    X_flow,
    y,
    label_encoder,
    benign_target_ratio=0.4,
    min_target=3000,
    special_targets=None,
):
    special_targets = special_targets or {"Sql Injection": 3000, "XSS": 3000}

    benign_id = next(
        (i for i, name in enumerate(label_encoder.classes_) if "BENIGN" in str(name).upper()),
        None,
    )
    if benign_id is None:
        return X_packet, X_flow, y

    counts = Counter(y)
    benign_count = counts.get(benign_id, 0)
    non_benign_count = len(y) - benign_count
    if non_benign_count <= 0:
        return X_packet, X_flow, y

    target_benign = min(
        int((benign_target_ratio * non_benign_count) / (1 - benign_target_ratio)),
        benign_count,
    )

    X_packet_flat = X_packet.reshape(X_packet.shape[0], -1)
    X_flow_flat = X_flow.reshape(X_flow.shape[0], -1)
    X_combined = np.hstack([X_packet_flat, X_flow_flat])

    if target_benign < benign_count:
        sampler = RandomUnderSampler(
            sampling_strategy={benign_id: target_benign},
            random_state=SEED,
        )
        X_combined, y = sampler.fit_resample(X_combined, y)

    counts = Counter(y)
    sampling_strategy = {}
    for class_id, class_name in enumerate(label_encoder.classes_):
        if class_id == benign_id:
            continue
        current = counts.get(class_id, 0)
        target = next(
            (v for k, v in special_targets.items() if k.lower() in str(class_name).lower()),
            min_target,
        )
        if 0 < current < target:
            sampling_strategy[class_id] = target

    if sampling_strategy:
        sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=SEED)
        X_combined, y = sampler.fit_resample(X_combined, y)

    packet_dim = X_packet_flat.shape[1]
    X_packet = X_combined[:, :packet_dim].reshape(-1, *X_packet.shape[1:])
    X_flow = X_combined[:, packet_dim:].reshape(-1, *X_flow.shape[1:])

    return X_packet, X_flow, y


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(model, train_data, train_labels, val_data, val_labels, model_name, epochs=10, batch_size=32):
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_DIR, f"best_{model_name}.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
    ]

    return model.fit(
        train_data,
        train_labels,
        validation_data=(val_data, val_labels),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )


def evaluate_model(model, test_data, test_labels, class_names):
    y_pred = np.argmax(model.predict(test_data, verbose=0), axis=1)

    metrics = {
        # "accuracy": accuracy_score(test_labels, y_pred),
        "precision_macro": precision_score(test_labels, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(test_labels, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(test_labels, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(test_labels, y_pred, average="weighted", zero_division=0),
        "report": classification_report(
            test_labels,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
    }
    return metrics


def main():
    data = load_raw_data()
    if data is None:
        return

    packet_df, flow_df, y_raw = data
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    num_classes = len(label_encoder.classes_)

    indices = np.arange(len(y))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices, y, test_size=0.4, random_state=SEED, stratify=y
    )
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    packet_train_df = packet_df.iloc[train_idx].reset_index(drop=True)
    packet_val_df = packet_df.iloc[val_idx].reset_index(drop=True)
    packet_test_df = packet_df.iloc[test_idx].reset_index(drop=True)

    flow_train_df = flow_df.iloc[train_idx].reset_index(drop=True)
    flow_val_df = flow_df.iloc[val_idx].reset_index(drop=True)
    flow_test_df = flow_df.iloc[test_idx].reset_index(drop=True)

    packet_preproc = fit_packet_preprocessor(packet_train_df, keep_bytes=1500)
    flow_preproc = fit_flow_preprocessor(flow_train_df)

    X_packet_train = transform_packet_data(packet_train_df, packet_preproc)
    X_packet_val = transform_packet_data(packet_val_df, packet_preproc)
    X_packet_test = transform_packet_data(packet_test_df, packet_preproc)

    X_flow_train = transform_flow_data(flow_train_df, flow_preproc)
    X_flow_val = transform_flow_data(flow_val_df, flow_preproc)
    X_flow_test = transform_flow_data(flow_test_df, flow_preproc)

    X_packet_train, X_flow_train, y_train = balance_training_data(
        X_packet_train,
        X_flow_train,
        y_train,
        label_encoder,
    )

    models_config = {
        "PacketOnly": (
            compile_model(
                create_packet_only_model(
                    (packet_preproc["height"], packet_preproc["width"], 1),
                    num_classes,
                )
            ),
            X_packet_train,
            X_packet_val,
            X_packet_test,
        ),
        "FlowOnly": (
            compile_model(create_flow_only_model((9, 9, 1), num_classes)),
            X_flow_train,
            X_flow_val,
            X_flow_test,
        ),
        "Multimodal": (
            compile_model(
                create_multimodal_model(
                    (packet_preproc["height"], packet_preproc["width"], 1),
                    (9, 9, 1),
                    num_classes,
                )
            ),
            [X_packet_train, X_flow_train],
            [X_packet_val, X_flow_val],
            [X_packet_test, X_flow_test],
        ),
    }

    results = []
    reports = {}

    for name, (model, train_data, val_data, test_data) in models_config.items():
        print(f"Training {name}...")
        train_model(model, train_data, y_train, val_data, y_val, name)
        metrics = evaluate_model(model, test_data, y_test, label_encoder.classes_)
        reports[name] = metrics["report"]

        model.save(os.path.join(MODEL_DIR, f"{name}.h5"))
        results.append(
            {
                "Model": name,
                # "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision_macro"],
                "Recall": metrics["recall_macro"],
                "Macro F1": metrics["f1_macro"],
                "Weighted F1": metrics["f1_weighted"],
            }
        )

    joblib.dump(packet_preproc["scaler"], os.path.join(MODEL_DIR, "packet_scaler.pkl"))
    joblib.dump(flow_preproc["scaler"], os.path.join(MODEL_DIR, "flow_scaler.pkl"))
    joblib.dump(packet_preproc["protocol_encoder"], os.path.join(MODEL_DIR, "packet_protocol_encoder.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

    summary_df = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "comparison_summary.csv"), index=False)

    for name, report in reports.items():
        print(f"\n{name} classification report:")
        print(report)

    print("\nSummary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

    main()