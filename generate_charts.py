import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")  # Render PNGs cleanly without opening GUI windows
import matplotlib.pyplot as plt

# Paths
MODEL_PATH = "asl_cnn_model.h5"
TEST_CSV = os.path.join("sign_mnist_test", "sign_mnist_test.csv")
OUTPUT_DIR = "presentation_charts"
DPI = 300

# Sign Language MNIST labels (0-24, skipping 9 for J)
LABEL_MAP = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O", 15: "P", 16: "Q", 17: "R",
    18: "S", 19: "T", 20: "U", 21: "V", 22: "W", 23: "X", 24: "Y"
}
VALID_LABELS = sorted(LABEL_MAP.keys())
LETTERS = [LABEL_MAP[k] for k in VALID_LABELS]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(VALID_LABELS)}

# Logged training history from your train_model.py run (Epochs 1-11)
TRAINING_HISTORY = {
    "epochs": list(range(1, 12)),
    "accuracy": [0.5464, 0.8332, 0.9082, 0.9394, 0.9545, 0.9619, 0.9737, 0.9765, 0.9806, 0.9837, 0.9858],
    "val_accuracy": [0.5144, 0.9716, 0.9788, 0.9852, 0.9824, 0.9458, 1.0000, 0.9996, 0.9985, 1.0000, 1.0000],
    "loss": [1.4994, 0.4928, 0.2729, 0.1846, 0.1414, 0.1176, 0.0818, 0.0704, 0.0629, 0.0524, 0.0463],
    "val_loss": [1.5618, 0.1112, 0.0656, 0.0482, 0.0504, 0.1532, 0.0032, 0.0041, 0.0079, 0.0022, 0.0015],
}

# Clean slide-ready styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_test_data(csv_path):
    df = pd.read_csv(csv_path)
    y = df["label"].values
    X = df.drop("label", axis=1).values.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    return X, y


def plot_sample_grid(X_test, y_test, out_path):
    """4x6 grid showing one clean test image for each of the 24 static ASL letters."""
    fig, axes = plt.subplots(4, 6, figsize=(10.5, 7.2))
    fig.suptitle(
        "Sign Language MNIST: All 24 Static ASL Classes (28×28 Grayscale)",
        fontsize=15, fontweight="bold", y=0.98
    )

    for idx, label in enumerate(VALID_LABELS):
        ax = axes[idx // 6, idx % 6]
        sample_idx = np.where(y_test == label)[0][0]
        ax.imshow(X_test[sample_idx].squeeze(), cmap="gray")
        ax.set_title(f"Letter {LABEL_MAP[label]}", fontsize=11, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CCCCCC")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history, out_path):
    """Side-by-side Training vs. Validation Accuracy and Loss curves."""
    epochs = history["epochs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Accuracy subplot
    ax1.plot(epochs, [v * 100 for v in history["accuracy"]], "o-", color="#2563EB", lw=2.2, label="Training Accuracy")
    ax1.plot(epochs, [v * 100 for v in history["val_accuracy"]], "s-", color="#10B981", lw=2.2, label="Validation Accuracy")
    ax1.axvline(7, color="#6B7280", linestyle="--", alpha=0.7, lw=1.2)
    ax1.text(7.15, 62, "LR Reduced\n(0.001 → 0.0005)", fontsize=9.5, color="#4B5563")
    ax1.set_title("Model Accuracy Across Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(epochs)
    ax1.set_ylim(45, 103)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, loc="lower right")

    # Loss subplot
    ax2.plot(epochs, history["loss"], "o-", color="#2563EB", lw=2.2, label="Training Loss")
    ax2.plot(epochs, history["val_loss"], "s-", color="#EF4444", lw=2.2, label="Validation Loss")
    ax2.axvline(7, color="#6B7280", linestyle="--", alpha=0.7, lw=1.2)
    ax2.set_title("Model Loss Across Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sparse Categorical Cross-Entropy")
    ax2.set_xticks(epochs)
    ax2.set_ylim(-0.05, 1.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, out_path):
    """24x24 annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(11.5, 9.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Number of Test Samples", fontsize=11)

    ax.set_title("Test Set Confusion Matrix (24 Static ASL Letters)", pad=14)
    ax.set_xlabel("Predicted Letter", labelpad=10)
    ax.set_ylabel("True Letter", labelpad=10)
    ax.set_xticks(np.arange(len(LETTERS)))
    ax.set_yticks(np.arange(len(LETTERS)))
    ax.set_xticklabels(LETTERS, fontsize=10)
    ax.set_yticklabels(LETTERS, fontsize=10)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D1D5DB")

    threshold = cm.max() * 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                color = "white" if val > threshold else "#111827"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_per_letter_accuracy(per_letter_acc, counts, overall_acc, out_path):
    """Bar chart of per-letter accuracy with sample count labels."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(LETTERS))
    bars = ax.bar(x, per_letter_acc * 100, color="#2563EB", alpha=0.88, width=0.7)

    ax.axhline(overall_acc * 100, color="#EF4444", linestyle="--", lw=1.6,
               label=f"Overall Test Accuracy ({overall_acc * 100:.2f}%)")

    for bar, acc, n in zip(bars, per_letter_acc, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"n={n}",
            ha="center", va="bottom", fontsize=7.8, color="#374151", rotation=90
        )

    ax.set_title("Per-Letter Test Accuracy & Sample Distribution (n = 7,172)")
    ax.set_xlabel("ASL Letter")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(LETTERS, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_letter_confidence(mean_conf, min_conf, out_path):
    """Shows mean softmax confidence per letter (useful when accuracy is 100%)."""
    order = np.argsort(mean_conf)
    sorted_letters = [LETTERS[i] for i in order]
    sorted_mean = mean_conf[order] * 100
    sorted_min = min_conf[order] * 100

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    y_pos = np.arange(len(sorted_letters))

    ax.barh(y_pos, sorted_mean, color="#0D9488", alpha=0.85, height=0.68, label="Mean Prediction Confidence")
    ax.scatter(sorted_min, y_pos, color="#F59E0B", zorder=5, s=36, label="Lowest Single-Sample Confidence")

    zoom_min = max(0, np.floor(min(sorted_min.min(), 85) / 5) * 5)
    ax.set_xlim(zoom_min, 100.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_letters, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Softmax Confidence (%)")
    ax.set_title("Model Certainty by Letter (Sorted from Lowest to Highest Mean Confidence)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading test dataset and trained CNN...")
    X_test, y_test = load_test_data(TEST_CSV)
    model = tf.keras.models.load_model(MODEL_PATH)

    # Batch evaluation
    preds = model.predict(X_test, batch_size=128, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    confidences = np.max(preds, axis=1)

    # Measure single-frame CPU inference latency (simulating live webcam)
    warmup = model.predict(X_test[:1], verbose=0)
    _ = warmup
    n_bench = 100
    t0 = time.perf_counter()
    for i in range(n_bench):
        _ = model(X_test[i:i + 1], training=False)
    avg_latency_ms = ((time.perf_counter() - t0) / n_bench) * 1000

    # Build 24x24 confusion matrix and per-letter metrics
    n_classes = len(VALID_LABELS)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_lbl, pred_lbl in zip(y_test, y_pred):
        if true_lbl in LABEL_TO_IDX and pred_lbl in LABEL_TO_IDX:
            cm[LABEL_TO_IDX[true_lbl], LABEL_TO_IDX[pred_lbl]] += 1

    counts = cm.sum(axis=1)
    correct = np.diag(cm)
    per_letter_acc = np.divide(correct, counts, out=np.zeros_like(correct, dtype=float), where=counts > 0)
    overall_acc = float(np.mean(y_pred == y_test))

    # Macro precision, recall, F1 (no sklearn needed)
    pred_totals = cm.sum(axis=0)
    precision = np.divide(correct, pred_totals, out=np.zeros_like(correct, dtype=float), where=pred_totals > 0)
    recall = per_letter_acc
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)

    mean_conf = np.array([confidences[y_test == lbl].mean() for lbl in VALID_LABELS])
    min_conf = np.array([confidences[y_test == lbl].min() for lbl in VALID_LABELS])

    # Export all 5 presentation charts
    plot_sample_grid(X_test, y_test, os.path.join(OUTPUT_DIR, "1_dataset_sample_grid.png"))
    plot_training_curves(TRAINING_HISTORY, os.path.join(OUTPUT_DIR, "2_training_curves.png"))
    plot_confusion_matrix(cm, os.path.join(OUTPUT_DIR, "3_confusion_matrix.png"))
    plot_per_letter_accuracy(per_letter_acc, counts, overall_acc, os.path.join(OUTPUT_DIR, "4_per_letter_accuracy.png"))
    plot_letter_confidence(mean_conf, min_conf, os.path.join(OUTPUT_DIR, "5_letter_confidence.png"))

    print("\n--- Evaluation Metrics for Your Slides ---")
    print(f"Total Test Samples:      {len(y_test)}")
    print(f"Misclassified Samples:   {int(np.sum(y_pred != y_test))}")
    print(f"Overall Test Accuracy:   {overall_acc * 100:.2f}%")
    print(f"Macro Precision / F1:    {precision.mean() * 100:.2f}% / {f1.mean() * 100:.2f}%")
    print(f"Mean Softmax Confidence: {confidences.mean() * 100:.2f}%")
    print(f"Single-Frame Latency:    {avg_latency_ms:.2f} ms/frame (~{1000 / avg_latency_ms:.0f} FPS theoretical CNN max)")
    print(f"\nSaved 5 high-resolution (300 DPI) charts to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()