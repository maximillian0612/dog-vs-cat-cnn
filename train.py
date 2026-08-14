"""
train.py
--------
PROJECT 5: Dog vs Cat CNN

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit code lives here.

Trains and compares TWO approaches to the same image classification task:

  Model A -- Custom CNN, trained from scratch (Conv2D/MaxPooling stack + data augmentation)
  Model B -- Transfer learning (frozen MobileNetV2 pretrained on ImageNet + small classifier head)

Both are evaluated on the SAME held-out test split for a fair comparison.

REQUIRES: dogs-vs-cats-data.zip extracted into data/ first (see README).

Outputs:
    models/custom_cnn.keras
    models/transfer_mobilenetv2.keras
    metrics.json
    screenshots/*.png (7 plots)

Run:
    python train.py
    python train.py --epochs-custom 25 --epochs-transfer 12
"""

import argparse
import json
import locale
import sys
from datetime import datetime
from pathlib import Path

# Same Windows-encoding fix learned the hard way in Project 4: file writes
# without an explicit encoding default to the OS code page (cp1252 on
# Windows) instead of UTF-8, which can crash on stray characters. Applying
# this proactively here rather than waiting to hit it again. No effect on
# Linux/macOS, which already default to UTF-8.
if sys.platform == "win32":
    locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)

from image_utils import IMG_SIZE, CLASS_NAMES

DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODELS_DIR = Path("models")
SCREENSHOTS_DIR = Path("screenshots")
METRICS_PATH = Path("metrics.json")

# GitHub-hosted mirror of the exact weights file Keras itself would fetch
# from storage.googleapis.com -- used because that host isn't reachable
# from every network, while GitHub release assets are.
MOBILENET_WEIGHTS_URL = (
    "https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/"
    "download/v1.1/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5"
)

CUSTOM_MODEL_PATH = MODELS_DIR / "custom_cnn.keras"
TRANSFER_MODEL_PATH = MODELS_DIR / "transfer_mobilenetv2.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Dog vs Cat CNN models.")
    parser.add_argument("--epochs-custom", type=int, default=20)
    parser.add_argument("--epochs-transfer", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def check_data() -> None:
    for split, cls in [("train", "cats"), ("train", "dogs"), ("test", "cats"), ("test", "dogs")]:
        path = DATA_DIR / split / cls
        if not path.exists() or not any(path.iterdir()):
            raise FileNotFoundError(
                f"{path} is missing or empty. Download dogs-vs-cats-data.zip "
                f"and extract it into data/ first -- see the README's "
                f"'How to Run' section."
            )
    print("=" * 60)
    print("DATA CHECK")
    print("=" * 60)
    print(f"Train: {len(list((TRAIN_DIR/'cats').iterdir()))} cats, {len(list((TRAIN_DIR/'dogs').iterdir()))} dogs")
    print(f"Test:  {len(list((TEST_DIR/'cats').iterdir()))} cats, {len(list((TEST_DIR/'dogs').iterdir()))} dogs")


def load_datasets(batch_size: int, seed: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
        validation_split=0.2, subset="training", seed=seed, label_mode="binary",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
        validation_split=0.2, subset="validation", seed=seed, label_mode="binary",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
        shuffle=False, label_mode="binary",
    )
    print(f"\nClass indices confirmed: {train_ds.class_names} -> [0, 1] (alphabetical)")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=seed).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)
    return train_ds, val_ds, test_ds


def plot_sample_grid(train_ds) -> None:
    plt.figure(figsize=(9, 9))
    for images, labels in train_ds.take(1):
        for i in range(9):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(CLASS_NAMES[int(labels[i][0])])
            plt.axis("off")
    plt.suptitle("Sample Training Images")
    path = SCREENSHOTS_DIR / "sample_images.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_augmentation_demo(train_ds, augmentation) -> None:
    plt.figure(figsize=(9, 9))
    for images, _ in train_ds.take(1):
        image = images[0]
        for i in range(9):
            plt.subplot(3, 3, i + 1)
            augmented = augmentation(tf.expand_dims(image, 0), training=True)
            plt.imshow(augmented[0].numpy().astype("uint8"))
            plt.axis("off")
        break
    plt.suptitle("Data Augmentation -- 9 Random Versions of ONE Training Image")
    path = SCREENSHOTS_DIR / "augmentation_demo.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def build_custom_cnn(seed: int):
    """
    Trained entirely from scratch -- every filter starts random and has to
    learn what an edge, a texture, an ear shape looks like using only the
    ~1,920 training images below. Data augmentation (flip/rotate/zoom)
    effectively multiplies that limited data by generating new plausible
    variations on the fly, every epoch.
    """
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
        tf.keras.layers.RandomZoom(0.1, seed=seed),
    ], name="augmentation")

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        augmentation,
        tf.keras.layers.Rescaling(1. / 255),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="custom_cnn")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model, augmentation


def build_transfer_model(seed: int):
    """
    MobileNetV2's convolutional base is loaded with weights already trained
    on 1.4 million ImageNet images (which include many animal classes) and
    then FROZEN -- its filters are used as-is, not updated. Only a small
    new classifier head is trained on top. This is why it needs far fewer
    epochs and far less data to reach far higher accuracy than the custom
    CNN above: it isn't learning what edges and fur look like from
    scratch, it already knows.
    """
    weights_path = tf.keras.utils.get_file(
        fname="mobilenetv2_128_notop.h5",
        origin=MOBILENET_WEIGHTS_URL,
        cache_subdir="weights",
        cache_dir=".",
    )
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None
    )
    base.load_weights(weights_path)
    base.trainable = False

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
    ], name="augmentation")

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="transfer_mobilenetv2")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate_binary(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def get_true_and_pred(model, test_ds):
    y_true, y_proba = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_proba.extend(preds.tolist())
        y_true.extend(labels.numpy().flatten().tolist())
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    y_pred = (y_proba >= 0.5).astype(int)
    return y_true, y_pred, y_proba


def plot_training_history(history, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title(f"{name} -- Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title(f"{name} -- Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    fname = f"training_history_{name.lower().replace(' ', '_')}.png"
    path = SCREENSHOTS_DIR / fname
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_roc_curves(results: dict) -> None:
    plt.figure(figsize=(7, 6))
    for name, (y_true, y_proba) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guessing")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    path = SCREENSHOTS_DIR / "roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_confusion_matrices(results: dict) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, (y_true, y_pred)) in zip(axes, results.items()):
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_feature_maps(model, sample_image) -> None:
    """
    Visualizes what the custom CNN's first two conv layers actually
    detect on a real test image -- the direct visual answer to "what does
    a CNN see?" This is the CNN equivalent of the coefficient plots in
    Projects 2-4, for a model that isn't linear/directly interpretable
    that way.

    Filters are ranked by activation energy and only the most-active ones
    are shown. Many filters in an undertrained CNN go essentially "dead"
    (near-zero activation everywhere, a real and well-documented ReLU
    phenomenon) -- showing filters in raw array order mostly displays
    blank panels, which is technically honest but not informative.
    Showing the most-active ones instead reveals real structure (edge
    detectors, silhouette/blob detectors) without hiding that dead units
    exist elsewhere in the layer.
    """
    conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    layer_outputs = [layer.output for layer in conv_layers[:2]]
    activation_model = tf.keras.Model(inputs=model.inputs, outputs=layer_outputs)
    activations = activation_model.predict(sample_image, verbose=0)

    fig, axes = plt.subplots(2, 8, figsize=(16, 4.8))
    for row, (layer, activation) in enumerate(zip(conv_layers[:2], activations)):
        energy = activation[0].reshape(-1, activation.shape[-1]).sum(axis=0)
        top_filters = np.argsort(energy)[::-1][:8]
        for col, filt_idx in enumerate(top_filters):
            axes[row, col].imshow(activation[0, :, :, filt_idx], cmap="viridis")
            axes[row, col].axis("off")
        axes[row, 0].set_title(f"{layer.name} -- 8 most active of {activation.shape[-1]} filters", loc="left", fontsize=9)
    plt.suptitle("What the Custom CNN's Early Layers Detect (on one real test image)")
    path = SCREENSHOTS_DIR / "feature_maps.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def main() -> None:
    args = parse_args()
    # sklearn's random_state doesn't cover TensorFlow -- seeding explicitly
    # is what actually makes reruns reproducible (learned in Project 4).
    tf.keras.utils.set_random_seed(args.random_state)

    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    check_data()
    train_ds, val_ds, test_ds = load_datasets(args.batch_size, args.random_state)
    plot_sample_grid(train_ds)

    # ---------------- Model A: Custom CNN from scratch ----------------
    print("\n" + "=" * 60)
    print("MODEL A: Custom CNN (trained from scratch)")
    print("=" * 60)
    custom_model, custom_augmentation = build_custom_cnn(args.random_state)
    custom_model.summary()
    plot_augmentation_demo(train_ds, custom_augmentation)

    early_stop_a = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    history_a = custom_model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs_custom,
        callbacks=[early_stop_a], verbose=2,
    )
    plot_training_history(history_a, "Custom CNN")

    y_true_a, y_pred_a, y_proba_a = get_true_and_pred(custom_model, test_ds)
    metrics_a = evaluate_binary(y_true_a, y_pred_a, y_proba_a)
    print("\nTest set results (Custom CNN):")
    for k, v in metrics_a.items():
        print(f"  {k}: {v:.4f}")

    for images, _ in test_ds.take(1):
        plot_feature_maps(custom_model, images[:1])
        break

    custom_model.save(CUSTOM_MODEL_PATH)
    print(f"Saved {CUSTOM_MODEL_PATH}")

    # ---------------- Model B: Transfer learning (MobileNetV2) ----------------
    print("\n" + "=" * 60)
    print("MODEL B: Transfer Learning (MobileNetV2, frozen base)")
    print("=" * 60)
    transfer_model = build_transfer_model(args.random_state)
    transfer_model.summary()

    early_stop_b = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history_b = transfer_model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs_transfer,
        callbacks=[early_stop_b], verbose=2,
    )
    plot_training_history(history_b, "Transfer Learning")

    y_true_b, y_pred_b, y_proba_b = get_true_and_pred(transfer_model, test_ds)
    metrics_b = evaluate_binary(y_true_b, y_pred_b, y_proba_b)
    print("\nTest set results (Transfer Learning):")
    for k, v in metrics_b.items():
        print(f"  {k}: {v:.4f}")

    transfer_model.save(TRANSFER_MODEL_PATH)
    print(f"Saved {TRANSFER_MODEL_PATH}")

    # ---------------- Comparison ----------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (test set)")
    print("=" * 60)
    print(f"{'Metric':12s} {'Custom CNN':>15s} {'Transfer Learn':>15s}")
    for k in metrics_a:
        print(f"{k:12s} {metrics_a[k]:>15.4f} {metrics_b[k]:>15.4f}")

    plot_roc_curves({"Custom CNN": (y_true_a, y_proba_a), "Transfer Learning": (y_true_b, y_proba_b)})
    plot_confusion_matrices({"Custom CNN": (y_true_a, y_pred_a), "Transfer Learning": (y_true_b, y_pred_b)})

    metrics_out = {
        "custom_cnn": metrics_a,
        "transfer_learning": metrics_b,
        "epochs_trained_custom": len(history_a.history["loss"]),
        "epochs_trained_transfer": len(history_b.history["loss"]),
        "img_size": IMG_SIZE,
        "batch_size": args.batch_size,
        "random_state": args.random_state,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nSaved {METRICS_PATH}")
    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
