import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
BATCH_SIZE = 16
EPOCHS = 10

# Debug run (set False for full training)
DEBUG_SMALL_RUN = False
DEBUG_TRAIN_N = 30
DEBUG_TEST_N = 10

# Backbone: "MobileNetV2" or "EfficientNetB0"
BACKBONE = "EfficientNetB0"

# GRU options
BIDIRECTIONAL = False
GRU_UNITS = 128
DROPOUT_RATE = 0.3

# Feature caching (strongly recommended)
USE_CACHED_FEATURES = False # set True to load .npy if already saved
CACHE_DIR = "cache_features"  # will be created
CACHE_TAG = f"{BACKBONE}_T{MAX_SEQ_LENGTH}_S{IMG_SIZE}"

# Train/val split
VAL_RATIO = 0.2
RANDOM_SEED = 0



# Video loading + uniform sampling
def load_video_uniform(
    path: str,
    max_frames: int = MAX_SEQ_LENGTH,
    resize: tuple = (IMG_SIZE, IMG_SIZE),
) -> np.ndarray | None:
    """
    Read a video and uniformly sample max_frames frames.
    Return shape: (max_frames, IMG_SIZE, IMG_SIZE, 3) float32
    If cannot read video or empty, return None.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    try:
        if total and total > 0:
            indices = np.linspace(0, total - 1, num=max_frames, dtype=np.int32)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    frames = []
                    break
                frame = cv2.resize(frame, resize)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

        # fallback sequential read
        if len(frames) == 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while len(frames) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, resize)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
    finally:
        cap.release()

    if len(frames) == 0:
        return None

    frames = np.array(frames, dtype=np.float32)

    # pad
    if len(frames) < max_frames:
        pad_len = max_frames - len(frames)
        pad = np.zeros((pad_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        frames = np.concatenate([frames, pad], axis=0)

    # truncate (safety)
    if len(frames) > max_frames:
        frames = frames[:max_frames]

    return frames



# Feature extractor
def build_feature_extractor(model_name: str = BACKBONE) -> keras.Model:
    """
    Pretrained CNN -> per-frame embedding
    Output dim:
      - MobileNetV2: 1280
      - EfficientNetB0: 1280
    """
    if model_name == "EfficientNetB0":
        base = keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )
        preprocess = keras.applications.efficientnet.preprocess_input
    else:
        base = keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )
        preprocess = keras.applications.mobilenet_v2.preprocess_input

    base.trainable = False
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = preprocess(inputs)
    outputs = base(x)
    return keras.Model(inputs, outputs, name=f"{model_name}_feature_extractor")



# Dataset preparation (extract features)
def prepare_dataset(
    df: pd.DataFrame,
    video_root: str,
    feature_extractor: keras.Model,
    label_to_id: dict,
) -> tuple[np.ndarray, np.ndarray]:
    all_features = []
    all_labels = []
    printed_example = False

    for _, row in df.iterrows():
        video_path = os.path.join(video_root, row["video_name"])

        if not printed_example:
            print("Example video path:", video_path)
            print("Exists?", os.path.exists(video_path))
            printed_example = True

        frames = load_video_uniform(video_path)
        if frames is None:
            print("WARNING: failed to read video:", video_path)
            continue

        # Identify padded frames (all zeros)
        is_padded = (frames.reshape(frames.shape[0], -1).sum(axis=1) == 0)  # (T,)

        # Extract features: (T, H, W, 3) -> (T, D)
        feats = feature_extractor.predict(frames, verbose=0).astype(np.float32)

        # IMPORTANT: make padded embeddings exactly zeros
        feats[is_padded] = 0.0

        all_features.append(feats)
        all_labels.append(label_to_id[row["tag"]])

    if len(all_features) == 0:
        raise RuntimeError(
            f"No videos were successfully processed from root='{video_root}'. "
            f"Check paths/codecs."
        )

    X = np.stack(all_features).astype(np.float32)  # (N, T, D)
    y = np.array(all_labels).astype(np.int32)      # (N,)
    return X, y



# GRU classifier
def build_gru_classifier(
    num_features: int,
    num_classes: int,
    bidirectional: bool = False,
) -> keras.Model:
    inputs = keras.Input((MAX_SEQ_LENGTH, num_features))

    # Mask padded embeddings (we ensured padded embeddings are exactly 0.0)
    x = layers.Masking(mask_value=0.0)(inputs)

    if bidirectional:
        x = layers.Bidirectional(layers.GRU(GRU_UNITS))(x)
    else:
        x = layers.GRU(GRU_UNITS)(x)

    x = layers.Dropout(DROPOUT_RATE)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



# Stratified split (no sklearn needed)
def stratified_split(X, y, val_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idxs = np.arange(len(y))

    train_idx = []
    val_idx = []

    for cls in np.unique(y):
        cls_idxs = idxs[y == cls]
        rng.shuffle(cls_idxs)
        n_val = max(1, int(len(cls_idxs) * val_ratio)) if len(cls_idxs) > 1 else 0
        val_idx.extend(cls_idxs[:n_val])
        train_idx.extend(cls_idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def cache_paths(split_name: str):
    os.makedirs(CACHE_DIR, exist_ok=True)
    x_path = os.path.join(CACHE_DIR, f"X_{split_name}_{CACHE_TAG}.npy")
    y_path = os.path.join(CACHE_DIR, f"y_{split_name}_{CACHE_TAG}.npy")
    return x_path, y_path


def main():
    # Read CSV
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    print("Train size (csv):", len(train_df))
    print("Test size (csv):", len(test_df))
    print("Train class counts:\n", train_df["tag"].value_counts())
    print("Test class counts:\n", test_df["tag"].value_counts())

    # Roots
    train_root = "train"
    test_root = "test"

    # Optional: small run
    if DEBUG_SMALL_RUN:
        train_df = train_df.sample(DEBUG_TRAIN_N, random_state=RANDOM_SEED).reset_index(drop=True)
        test_df = test_df.sample(DEBUG_TEST_N, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"[DEBUG] Using small subset: train={len(train_df)}, test={len(test_df)}")

    # Label mapping (train defines label space)
    labels = sorted(train_df["tag"].unique())
    label_to_id = {lab: i for i, lab in enumerate(labels)}
    num_classes = len(labels)
    print("Classes:", labels)

    # Check test labels are known
    unknown = set(test_df["tag"].unique()) - set(labels)
    if len(unknown) > 0:
        raise ValueError(f"Unknown labels in test set: {unknown}")

    # Feature extractor
    feature_extractor = build_feature_extractor(BACKBONE)
    print("Backbone:", BACKBONE)

    # Load cached features if requested
    X_train_path, y_train_path = cache_paths("train")
    X_test_path, y_test_path = cache_paths("test")

    if USE_CACHED_FEATURES and os.path.exists(X_train_path) and os.path.exists(X_test_path):
        print("Loading cached features...")
        X_train = np.load(X_train_path)
        y_train = np.load(y_train_path)
        X_test = np.load(X_test_path)
        y_test = np.load(y_test_path)
    else:
        # Extract features
        print("Extracting train features...")
        X_train, y_train = prepare_dataset(train_df, train_root, feature_extractor, label_to_id)

        print("Extracting test features...")
        X_test, y_test = prepare_dataset(test_df, test_root, feature_extractor, label_to_id)

        # Save cache
        np.save(X_train_path, X_train)
        np.save(y_train_path, y_train)
        np.save(X_test_path, X_test)
        np.save(y_test_path, y_test)
        print("Saved cached features to:", CACHE_DIR)

    print("X_train shape:", X_train.shape, "y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape, "y_test shape:", y_test.shape)

    # Split train/val (stratified)
    X_tr, y_tr, X_val, y_val = stratified_split(X_train, y_train, val_ratio=VAL_RATIO, seed=RANDOM_SEED)
    print("Train split:", X_tr.shape, "Val split:", X_val.shape)

    # Build & train GRU
    num_features = X_train.shape[-1]
    model = build_gru_classifier(num_features, num_classes, bidirectional=BIDIRECTIONAL)
    model.summary()

    model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val) if len(X_val) > 0 else None,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=BATCH_SIZE, verbose=1)
    print("Test accuracy:", float(test_acc))


if __name__ == "__main__":
    main()