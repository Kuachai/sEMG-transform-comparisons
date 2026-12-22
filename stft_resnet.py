# Train and evaluate a lightweight ResNet-18 on cached Hyser STFT magnitudes.

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# Hyser dataset location and recording selection
# Update this path to the local Hyser dataset directory.
DATASET_PATH = Path("C:/Data/pr_dataset")
CACHE_DIR = DATASET_PATH.parent / "pr_stft_cache" / "paper_v2"
MANIFEST = CACHE_DIR / "manifest.csv"
SESSIONS = ("session1",)
SUBJECTS = tuple(f"subject{i:02d}" for i in range(1, 21))
TASK = "dynamic"
N_FOLDS = 6
SEED = 42
INPUT_SHAPE = (16, 16, 192)
NUM_CLASSES = 34

# Training configuration
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4
BASE_WIDTH = 16
EARLY_STOPPING = True
PATIENCE = 15
OUTPUT_DIR = CACHE_DIR / f"resnet18_stft_w{BASE_WIDTH}_cv_val"


# Filter the manifest and map gesture labels to consecutive class indices.
def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST}. Check CACHE_DIR or run the cache generator.")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"session", "subject", "task", "gesture", "sample", "window_count", "cache_path"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {MANIFEST}: {sorted(missing)}")
        all_rows = list(reader)
    selected = []
    labels_by_session = defaultdict(set)
    for line, r in enumerate(all_rows, start=2):
        if r["session"] not in SESSIONS or r["subject"] not in SUBJECTS or r["task"] != TASK:
            continue
        row = dict(r)
        try:
            for key in ("gesture", "sample", "window_count"):
                row[key] = int(row[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {key} in {MANIFEST} at row {line}") from exc
        if row["window_count"] < 1 or not row["cache_path"]:
            raise ValueError(f"Invalid window count or cache path in {MANIFEST} at row {line}")
        selected.append(row)
        labels_by_session[row["session"]].add(row["gesture"])
    if not selected:
        raise ValueError(f"No recordings in {MANIFEST} match SESSIONS, SUBJECTS and TASK.")
    gestures = sorted(set().union(*labels_by_session.values()))
    class_lookup = {g: i for i, g in enumerate(gestures)}
    selected.sort(key=lambda r: (r["session"], r["subject"], r["sample"]))
    for index, row in enumerate(selected):
        row["id"] = index
        row["class_id"] = class_lookup[row["gesture"]]
    return selected, gestures


# Split recordings within each subject and gesture. All windows from one recording stay together.
def assign_folds(rows):
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["session"], row["subject"], row["gesture"])].append(row)
    for group in sorted(groups):
        members = groups[group]
        order = rng.permutation(len(members))
        candidate_folds = rng.permutation(N_FOLDS)
        for i, member_idx in enumerate(order):
            members[int(member_idx)]["fold"] = int(candidate_folds[i % N_FOLDS])


def split_one_session(rows, session, test_fold):
    in_session = [r for r in rows if r["session"] == session]

    # Reserve the next fold for validation, wrapping back to the first fold.
    val_fold = (test_fold + 1) % N_FOLDS
    train_rows = [r for r in in_session if r["fold"] not in (test_fold, val_fold)]
    val_rows = [r for r in in_session if r["fold"] == val_fold]
    test_rows = [r for r in in_session if r["fold"] == test_fold]
    return train_rows, val_rows, test_rows


# Use one-based fold numbers in the exported CSV.
def save_assignments(rows):
    output = OUTPUT_DIR / "fold_assignments.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        fields = (
            "session",
            "subject",
            "task",
            "sample",
            "gesture",
            "fold",
            "window_count",
            "cache_path",
        )
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] if k != "fold" else r[k] + 1 for k in fields} for r in rows)


# Store per-recording sums so each fold can compute its mean without rereading every file.
def compute_input_sums(rows):
    sums = np.zeros((len(rows), INPUT_SHAPE[-1]), dtype=np.float64)
    pixel_counts = np.zeros(len(rows), dtype=np.int64)
    for i, row in enumerate(rows, start=1):
        path = row["cache_path"]
        try:
            x = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f"Cannot read {path}. Check the path or rebuild the cache.") from exc
        expected = (row["window_count"], *INPUT_SHAPE)
        if x.shape != expected:
            raise ValueError(f"Cache shape mismatch in {path}. Expected {expected}, got {x.shape}.")
        sums[row["id"]] = x.sum(axis=(0, 1, 2), dtype=np.float64)
        pixel_counts[row["id"]] = len(x) * INPUT_SHAPE[0] * INPUT_SHAPE[1]
        del x
        if i % 500 == 0 or i == len(rows):
            print(f"Processed {i}/{len(rows)} cache files", flush=True)
    return sums, pixel_counts


# Center each feature using only the training recordings for this fold.
def training_input_mean(train_rows, sums, pixel_counts):
    ids = np.array([r["id"] for r in train_rows], dtype=np.intp)
    return (sums[ids].sum(axis=0) / pixel_counts[ids].sum()).astype(np.float32)


class WindowSequence(tf.keras.utils.Sequence):
    def __init__(self, rows, shuffle, seed):
        super().__init__(workers=1, max_queue_size=2)
        self.rows = rows
        counts = [r["window_count"] for r in rows]
        self.record_ids = np.repeat(np.arange(len(rows), dtype=np.int32), counts)
        self.window_ids = np.concatenate([np.arange(count, dtype=np.int32) for count in counts])
        self.order = np.arange(len(self.window_ids), dtype=np.int32)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        # Keep recently accessed recordings memory-mapped across batches.
        self.open_npy = lru_cache(maxsize=24)(
            lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
        )
        self.on_epoch_end()

    def __len__(self):
        return (len(self.order) + BATCH_SIZE - 1) // BATCH_SIZE

    def __getitem__(self, index):
        chosen = self.order[index * BATCH_SIZE : (index + 1) * BATCH_SIZE]
        record_ids = self.record_ids[chosen]
        window_ids = self.window_ids[chosen]
        features = np.empty((len(chosen), *INPUT_SHAPE), dtype=np.float32)
        labels = np.empty(len(chosen), dtype=np.int32)

        # Read windows from the same file together while preserving the batch order.
        for rid in np.unique(record_ids):
            positions = np.flatnonzero(record_ids == rid)
            row = self.rows[int(rid)]
            cached = self.open_npy(row["cache_path"])
            features[positions] = cached[window_ids[positions]]
            labels[positions] = row["class_id"]
        return features, labels

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def residual_block(x, filters, stride=1, name="block"):
    shortcut = x

    y = layers.Conv2D(
        filters,
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv1",
    )(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.ReLU(name=f"{name}_relu1")(y)
    y = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv2",
    )(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)

    # Project the shortcut when the spatial size or channel count changes.
    if stride != 1 or int(x.shape[-1]) != filters:
        shortcut = layers.Conv2D(
            filters,
            1,
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"{name}_projection",
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name}_projection_bn")(shortcut)

    y = layers.Add(name=f"{name}_add")([y, shortcut])
    return layers.ReLU(name=f"{name}_out")(y)


# Build the lightweight ResNet-18 classifier with fold-specific normalization.
def build_model(mean):
    inputs = layers.Input(shape=INPUT_SHAPE, name="stft_input")
    x = layers.Normalization(
        axis=-1,
        mean=mean,
        variance=np.ones(INPUT_SHAPE[-1], dtype=np.float32),
        name="train_fold_zero_center",
    )(inputs)
    x = layers.Conv2D(
        BASE_WIDTH,
        1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="stem_conv",
    )(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    for stage, filters in enumerate(
        (BASE_WIDTH, 2 * BASE_WIDTH, 4 * BASE_WIDTH, 8 * BASE_WIDTH), start=1
    ):
        stride = 1 if stage == 1 else 2
        x = residual_block(x, filters, stride, name=f"stage{stage}_block1")
        x = residual_block(x, filters, 1, name=f"stage{stage}_block2")

    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dropout(DROPOUT, name="classifier_dropout")(x)
    outputs = layers.Dense(
        NUM_CLASSES, activation="softmax", dtype="float32", name="gesture_classifier"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="hyser_stft_light_resnet18")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


# Average class probabilities across windows to predict the gesture for the recording.
def predict_one_recording(model, row):
    x = np.load(row["cache_path"], mmap_mode="r", allow_pickle=False)

    totals = np.zeros(NUM_CLASSES, dtype=np.float64)
    window_correct = 0
    for start in range(0, len(x), BATCH_SIZE):
        batch = np.asarray(x[start : start + BATCH_SIZE], dtype=np.float32)
        probabilities = model(batch, training=False).numpy()
        totals += probabilities.sum(axis=0, dtype=np.float64)

        # Score each window separately for the window-level accuracy metric.
        window_correct += int(np.count_nonzero(probabilities.argmax(axis=1) == row["class_id"]))
    return int(np.argmax(totals / len(x))), window_correct, len(x)


def write_csv(path, columns, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(records)


# Plot learning curves, held-out accuracy and the combined confusion matrix.
def plot_session_results(session, histories, fold_scores, confusion, gestures):
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 6))
    for fold, history in enumerate(histories, 1):
        ax.plot(
            np.arange(1, len(history["accuracy"]) + 1),
            np.asarray(history["accuracy"]) * 100,
            color=colors(fold - 1),
            label=f"Fold {fold} train",
        )
        ax.plot(
            np.arange(1, len(history["val_accuracy"]) + 1),
            np.asarray(history["val_accuracy"]) * 100,
            color=colors(fold - 1),
            linestyle="--",
            label=f"Fold {fold} val",
        )
    ax.set(
        xlabel="Epoch",
        ylabel="Window accuracy (%)",
        title=f"{session}: six-fold training and validation accuracy",
    )
    ax.set(xlim=(1, EPOCHS), ylim=(0, 100))
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{session}_train_val_accuracy.png", dpi=180)

    fig_loss, ax_loss = plt.subplots(figsize=(10, 6))
    for fold, history in enumerate(histories, 1):
        ax_loss.plot(
            np.arange(1, len(history["loss"]) + 1),
            history["loss"],
            color=colors(fold - 1),
            label=f"Fold {fold} train",
        )
        ax_loss.plot(
            np.arange(1, len(history["val_loss"]) + 1),
            history["val_loss"],
            color=colors(fold - 1),
            linestyle="--",
            label=f"Fold {fold} val",
        )
    ax_loss.set(
        xlabel="Epoch",
        ylabel="Loss",
        title=f"{session}: six-fold training and validation loss",
        xlim=(1, EPOCHS),
    )
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(ncol=2, fontsize=8)
    fig_loss.tight_layout()
    fig_loss.savefig(OUTPUT_DIR / f"{session}_train_val_loss.png", dpi=180)

    fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
    ax_bar.bar(np.arange(1, N_FOLDS + 1), np.asarray(fold_scores) * 100)
    ax_bar.set(
        xlabel="Held-out fold",
        ylabel="Test recording accuracy (%)",
        title=f"{session}: six-fold test accuracy",
        ylim=(0, 100),
    )

    ax_bar.set_xticks(np.arange(1, N_FOLDS + 1))
    fig_bar.tight_layout()
    fig_bar.savefig(OUTPUT_DIR / f"{session}_test_accuracy.png", dpi=180)

    fig_cm, ax_cm = plt.subplots(figsize=(11, 9))
    im = ax_cm.imshow(confusion, cmap="Blues")
    fig_cm.colorbar(im, ax=ax_cm)
    ax_cm.set(
        xlabel="Predicted gesture",
        ylabel="True gesture",
        title=f"{session}: all held-out recordings",
    )
    ax_cm.set_xticks(np.arange(NUM_CLASSES), labels=gestures, rotation=90)
    ax_cm.set_yticks(np.arange(NUM_CLASSES), labels=gestures)
    fig_cm.tight_layout()
    fig_cm.savefig(OUTPUT_DIR / f"{session}_confusion_matrix.png", dpi=180)


def main():
    tf.keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, gestures = load_manifest()
    assign_folds(rows)
    save_assignments(rows)
    print(f"Cache: {CACHE_DIR}")
    print(f"Sessions: {SESSIONS}, subjects: {len(SUBJECTS)} each")
    print("Split: 4/6 train + 1/6 validation + 1/6 test (approximately)")
    print(f"ResNet base width: {BASE_WIDTH}; early stopping: {EARLY_STOPPING}")
    print("Subjects overlap between train and test; this is recording-level CV.")
    print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"), flush=True)
    sums, pixels = compute_input_sums(rows)
    all_fold_metrics = []
    all_history = []
    all_predictions = []
    session_summary = []
    for session_index, session in enumerate(SESSIONS):
        histories = []
        scores = []
        matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for fold in range(N_FOLDS):
            # Start each fold with a fresh model and a reproducible seed.
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED + session_index * N_FOLDS + fold)
            train_rows, val_rows, test_rows = split_one_session(rows, session, fold)
            mean = training_input_mean(train_rows, sums, pixels)
            train_data = WindowSequence(
                train_rows, shuffle=True, seed=SEED + session_index * N_FOLDS + fold
            )
            val_data = WindowSequence(val_rows, shuffle=False, seed=SEED)
            print(
                f"\n{session} fold {fold + 1}/{N_FOLDS} | "
                f"train {len(train_rows)} recordings / {len(train_data.order)} windows | "
                f"val {len(val_rows)} recordings / {len(val_data.order)} windows | "
                f"test {len(test_rows)} recordings (val fold {(fold + 1) % N_FOLDS + 1})",
                flush=True,
            )

            model = build_model(mean)
            if session_index == 0 and fold == 0:
                model.summary()
            callbacks = []

            # Restore the weights from the epoch with the lowest validation loss.
            if EARLY_STOPPING:
                callbacks.append(
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        mode="min",
                        patience=PATIENCE,
                        restore_best_weights=True,
                        verbose=1,
                    )
                )
            fit = model.fit(
                train_data, validation_data=val_data, epochs=EPOCHS, callbacks=callbacks, verbose=2
            )
            metrics = ("accuracy", "loss", "val_accuracy", "val_loss")
            history = {k: list(fit.history[k]) for k in metrics}
            histories.append(history)
            for epoch in range(len(history["accuracy"])):
                all_history.append(
                    dict(
                        session=session,
                        fold=fold + 1,
                        epoch=epoch + 1,
                        **{k: history[k][epoch] for k in metrics},
                    )
                )
            selected_epoch = (
                int(np.argmin(history["val_loss"]))
                # Restore the weights from the epoch with the lowest validation loss.
                if EARLY_STOPPING
                else len(history["loss"]) - 1
            )
            print(
                f"Selected epoch: {selected_epoch + 1}; validation accuracy: "
                f"{history['val_accuracy'][selected_epoch]:.2%}",
                flush=True,
            )

            model_path = OUTPUT_DIR / f"{session}_fold{fold + 1}.keras"
            model.save(model_path)
            correct = 0
            window_correct = 0
            test_windows = 0
            for i, row in enumerate(test_rows, start=1):
                prediction_id, wc, nw = predict_one_recording(model, row)

                # Score each window separately for the window-level accuracy metric.
                window_correct += wc
                test_windows += nw
                if i % 200 == 0 or i == len(test_rows):
                    print(f"Evaluated {i}/{len(test_rows)} test recordings", flush=True)
                true_id = row["class_id"]
                is_correct = int(prediction_id == true_id)
                correct += is_correct
                matrix[true_id, prediction_id] += 1
                all_predictions.append(
                    dict(
                        session=session,
                        fold=fold + 1,
                        subject=row["subject"],
                        sample=row["sample"],
                        true_gesture=row["gesture"],
                        predicted_gesture=gestures[prediction_id],
                        correct=is_correct,
                    )
                )
            test_accuracy = correct / len(test_rows)
            scores.append(test_accuracy)
            all_fold_metrics.append(
                dict(
                    session=session,
                    fold=fold + 1,
                    validation_fold=(fold + 1) % N_FOLDS + 1,
                    train_recordings=len(train_rows),
                    val_recordings=len(val_rows),
                    test_recordings=len(test_rows),
                    train_windows=len(train_data.order),
                    val_windows=len(val_data.order),
                    epochs_trained=len(history["loss"]),
                    selected_epoch=selected_epoch + 1,
                    final_train_accuracy=history["accuracy"][-1],
                    selected_train_accuracy=history["accuracy"][selected_epoch],
                    selected_val_accuracy=history["val_accuracy"][selected_epoch],
                    selected_val_loss=history["val_loss"][selected_epoch],
                    best_val_accuracy=max(history["val_accuracy"]),
                    test_windows=test_windows,
                    test_window_accuracy=window_correct / test_windows,
                    test_recording_accuracy=test_accuracy,
                )
            )
            print(
                f"{session} fold {fold + 1} held-out window accuracy: "
                f"{window_correct / test_windows:.2%}",
                flush=True,
            )
            print(
                f"{session} fold {fold + 1} held-out recording accuracy: " f"{test_accuracy:.2%}",
                flush=True,
            )
            del model, train_data, val_data, fit, callbacks
        plot_session_results(session, histories, scores, matrix, gestures)
        session_overall = np.trace(matrix) / matrix.sum()
        session_summary.append(
            dict(
                session=session,
                mean_fold_accuracy=np.mean(scores),
                std_fold_accuracy=np.std(scores, ddof=1),
                mean_selected_val_accuracy=np.mean(
                    [
                        m["selected_val_accuracy"]
                        for m in all_fold_metrics
                        if m["session"] == session
                    ]
                ),
                overall_recording_accuracy=session_overall,
            )
        )
        print(f"\n{session} mean fold accuracy: {np.mean(scores):.2%}")
        print(f"{session} overall recording accuracy: {session_overall:.2%}")
    write_csv(
        OUTPUT_DIR / "training_history.csv",
        ("session", "fold", "epoch", "accuracy", "loss", "val_accuracy", "val_loss"),
        all_history,
    )
    write_csv(
        OUTPUT_DIR / "fold_results.csv",
        (
            "session",
            "fold",
            "validation_fold",
            "train_recordings",
            "val_recordings",
            "test_recordings",
            "train_windows",
            "val_windows",
            "epochs_trained",
            "selected_epoch",
            "final_train_accuracy",
            "selected_train_accuracy",
            "selected_val_accuracy",
            "selected_val_loss",
            "best_val_accuracy",
            "test_windows",
            "test_window_accuracy",
            "test_recording_accuracy",
        ),
        all_fold_metrics,
    )
    write_csv(
        OUTPUT_DIR / "recording_predictions.csv",
        ("session", "fold", "subject", "sample", "true_gesture", "predicted_gesture", "correct"),
        all_predictions,
    )
    write_csv(
        OUTPUT_DIR / "session_summary.csv",
        (
            "session",
            "mean_fold_accuracy",
            "std_fold_accuracy",
            "mean_selected_val_accuracy",
            "overall_recording_accuracy",
        ),
        session_summary,
    )
    print(f"\nData saved to:\n{OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
