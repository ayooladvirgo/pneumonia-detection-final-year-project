"""
Train and evaluate pneumonia detection model.
Saves metrics (including ROC-AUC and average precision), confusion matrix, ROC/PR curves,
training curves, and sample predictions under results/.
"""

from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.resnet50 import preprocess_input

from pneumonia_model import IMG_SIZE, build_model


BATCH_SIZE = 32
EPOCHS = 10
AUTOTUNE = tf.data.AUTOTUNE
RANDOM_STATE = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Binary labels: 0 = NORMAL, 1 = PNEUMONIA (alphabetical folder order from image_dataset_from_directory)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
RESULTS_SUBDIR = "results"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def count_images(directory: Path) -> int:
    """Count image files under a directory tree for split statistics."""
    return sum(1 for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def collect_labeled_image_paths(data_root: Path) -> tuple[list[str], np.ndarray]:
    """
    Collect all image paths from train/val/test folders and assign binary labels:
    NORMAL -> 0, PNEUMONIA -> 1.
    """
    image_paths: list[str] = []
    labels: list[int] = []
    for split_name in ("train", "val", "test"):
        split_dir = data_root / split_name
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            for image_path in class_dir.rglob("*"):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                    image_paths.append(str(image_path))
                    labels.append(class_idx)
    if not image_paths:
        raise ValueError("No images found under train/val/test class folders.")
    return image_paths, np.asarray(labels, dtype=np.int32)


def create_stratified_splits(
    image_paths: list[str],
    labels: np.ndarray,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray, list[str], np.ndarray]:
    """
    Create approximately 80/10/10 train/val/test splits with stratification by class.
    """
    if len(image_paths) != len(labels):
        raise ValueError("image_paths and labels length mismatch.")
    if len(np.unique(labels)) < 2:
        raise ValueError("Need both NORMAL and PNEUMONIA classes for stratified splitting.")

    # First split: 80% train, 20% temporary (val+test).
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=labels,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    # Second split temp 20% into val 10% and test 10% of full data.
    # test_size=0.5 here means half of temp => 10% of full set.
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        stratify=temp_labels,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def _load_and_preprocess_from_path(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Load an image path, resize, apply ResNet preprocess_input, and format binary label."""
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    label = tf.cast(label, tf.float32)
    label = tf.expand_dims(label, axis=-1)
    return image, label


def make_dataset_from_paths(image_paths: list[str], labels: np.ndarray, shuffle: bool) -> tf.data.Dataset:
    """Build tf.data dataset from explicit image paths and labels."""
    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    ds = ds.map(_load_and_preprocess_from_path, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=RANDOM_STATE, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    return ds.prefetch(AUTOTUNE)


def resolve_dataset_root(project_root: Path) -> Path:
    """Locate chest_xray root containing train, val, and test folders."""
    candidate_roots = [
        project_root / "chest_xray",
        project_root / "chest_xray" / "chest_xray",
    ]
    for root in candidate_roots:
        if (root / "train").exists() and (root / "val").exists() and (root / "test").exists():
            return root
    raise FileNotFoundError(
        "Could not find dataset root with train/val/test folders in expected locations."
    )


def ensure_results_structure(project_root: Path) -> dict[str, Path]:
    """
    Create the required results directory tree with os.makedirs and return all key paths.
    Structure:
    results/metrics, results/plots, results/predictions, results/data_info
    """
    base = project_root / RESULTS_SUBDIR
    metrics_dir = base / "metrics"
    plots_dir = base / "plots"
    predictions_dir = base / "predictions"
    data_info_dir = base / "data_info"

    # Create folders safely even if they already exist.
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(data_info_dir, exist_ok=True)

    return {
        "base": base,
        "metrics_dir": metrics_dir,
        "plots_dir": plots_dir,
        "predictions_dir": predictions_dir,
        "data_info_dir": data_info_dir,
        "metrics_txt": metrics_dir / "metrics.txt",
        "classification_report_txt": metrics_dir / "classification_report.txt",
        "accuracy_plot": plots_dir / "accuracy_plot.png",
        "loss_plot": plots_dir / "loss_plot.png",
        "confusion_matrix_plot": plots_dir / "confusion_matrix.png",
        "roc_curve_plot": plots_dir / "roc_curve.png",
        "pr_curve_plot": plots_dir / "pr_curve.png",
        "data_split_summary_txt": data_info_dir / "data_split_summary.txt",
    }


def dataset_root_label(data_root: Path) -> str:
    """Portable folder name for reports. Avoids writing a local absolute path."""
    return data_root.name or "chest_xray"


def save_data_split_summary(
    data_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
    split_summary_path: Path,
) -> None:
    """
    Write train/val/test counts and percentages to results/data_info/data_split_summary.txt.
    Split is created by stratified random sampling from all available images.
    """
    total = train_count + val_count + test_count
    if total == 0:
        return
    lines = [
        "Data split (by image count in dataset folders)",
        "=" * 50,
        f"Dataset root: {dataset_root_label(data_root)}",
        "",
        f"Train: {train_count} images ({100.0 * train_count / total:.2f}% of all images)",
        f"Val:   {val_count} images ({100.0 * val_count / total:.2f}%)",
        f"Test:  {test_count} images ({100.0 * test_count / total:.2f}%)",
        f"Total: {total}",
        "",
        f"Target ratio: Train/Val/Test = {int(TRAIN_RATIO*100)}/{int(VAL_RATIO*100)}/{int(TEST_RATIO*100)}",
        "Method: Stratified split by class label (NORMAL/PNEUMONIA).",
    ]
    split_summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved split summary to: {split_summary_path}")


def save_results_readme(
    output_paths: dict[str, Path],
    data_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
) -> None:
    """
    Create a professional README inside results/ for academic reporting and GitHub review.
    This file explains each artifact and references where metrics/plots are saved.
    """
    total = train_count + val_count + test_count
    if total > 0:
        train_pct = 100.0 * train_count / total
        val_pct = 100.0 * val_count / total
        test_pct = 100.0 * test_count / total
        split_line = (
            f"- Train: {train_count} ({train_pct:.2f}%)\n"
            f"- Validation: {val_count} ({val_pct:.2f}%)\n"
            f"- Test: {test_count} ({test_pct:.2f}%)\n"
            f"- Total: {total}\n"
        )
    else:
        split_line = "- Split info unavailable (no images found).\n"

    readme_text = (
        "# Pneumonia Detection Results\n\n"
        "This folder contains all outputs generated by `train.py` after training and evaluation.\n\n"
        "## Dataset Split\n\n"
        f"Dataset root: `{dataset_root_label(data_root)}`\n\n"
        f"{split_line}\n"
        "Detailed split file: `data_info/data_split_summary.txt`\n\n"
        "## Folder Structure\n\n"
        "- `metrics/`\n"
        "  - `metrics.txt` (headline metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR AUC)\n"
        "  - `classification_report.txt` (full scikit-learn classification report)\n"
        "- `plots/`\n"
        "  - `accuracy_plot.png`\n"
        "  - `loss_plot.png`\n"
        "  - `confusion_matrix.png`\n"
        "  - `roc_curve.png`\n"
        "  - `pr_curve.png`\n"
        "- `predictions/`\n"
        "  - `sample_1.png` to `sample_5.png` (test examples with true/predicted labels)\n"
        "- `data_info/`\n"
        "  - `data_split_summary.txt`\n\n"
        "## Recommended Reporting Flow\n\n"
        "1. Quote main performance numbers from `metrics/metrics.txt`.\n"
        "2. Include class-wise findings from `metrics/classification_report.txt`.\n"
        "3. Add `plots/confusion_matrix.png`, `plots/roc_curve.png`, and `plots/pr_curve.png` "
        "for diagnostic interpretation.\n"
        "4. Add training behavior using `plots/accuracy_plot.png` and `plots/loss_plot.png`.\n"
        "5. Use `predictions/sample_*.png` for qualitative examples in appendix/slides.\n\n"
        "## Reproducibility Note\n\n"
        "All files in this directory are generated automatically by running `python train.py`.\n"
    )
    readme_path = output_paths["base"] / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8")
    print(f"Saved results README to: {readme_path}")


def collect_test_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on the full test set and return ground truth, predicted class (0/1), and positive-class probabilities.
    """
    y_true = np.concatenate([labels.numpy().ravel() for _, labels in test_ds]).astype(int)
    y_prob = model.predict(test_ds, verbose=1).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    return y_true, y_pred, y_prob


def print_and_save_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    metrics_path: Path,
    classification_report_path: Path,
) -> None:
    """
    Compute accuracy, precision, recall, and F1 for the positive (PNEUMONIA) class;
    ROC-AUC and average precision (PR summary) from predicted probabilities;
    print them and write the full sklearn classification report to disk.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Threshold-free metrics need both classes in the test set labels.
    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(y_true, y_prob)
        avg_precision = average_precision_score(y_true, y_prob)
    else:
        roc_auc = float("nan")
        avg_precision = float("nan")
        print("Warning: only one class present in y_true; ROC-AUC and AP are undefined.")

    print("\n--- Test set metrics (overall accuracy + PNEUMONIA as positive class) ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}" if not np.isnan(roc_auc) else "ROC-AUC:   n/a")
    print(
        f"Avg Prec: {avg_precision:.4f} (area under precision–recall curve; PNEUMONIA positive)"
        if not np.isnan(avg_precision)
        else "Avg Prec:  n/a"
    )

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\n--- Full classification report (scikit-learn) ---")
    print(report)

    # Save concise headline metrics to metrics.txt for quick reference.
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Pneumonia detection — test set headline metrics\n")
        f.write("=" * 60 + "\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1-score:  {f1:.4f}\n")
        if not np.isnan(roc_auc):
            f.write(f"ROC-AUC:   {roc_auc:.4f}\n")
            f.write(f"Average precision (PR AUC): {avg_precision:.4f}\n")
        else:
            f.write("ROC-AUC / Average precision: n/a (single class in test labels)\n")
    print(f"Saved metrics to: {metrics_path}")

    # Save full per-class report separately for detailed analysis.
    with open(classification_report_path, "w", encoding="utf-8") as f:
        f.write("Pneumonia detection — test set classification report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1-score:  {f1:.4f}\n")
        if not np.isnan(roc_auc):
            f.write(f"ROC-AUC:   {roc_auc:.4f}\n")
            f.write(
                f"Average precision (PR AUC): {avg_precision:.4f} "
                "(score of PNEUMONIA class)\n"
            )
        else:
            f.write("ROC-AUC / Average precision: n/a (single class in test labels)\n")
        f.write("\n")
        f.write(report)
    print(f"Saved classification report to: {classification_report_path}")


def plot_confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    """Compute the confusion matrix and save a labeled heatmap (Actual vs Predicted) using matplotlib."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix to: {save_path}")


def plot_roc_curve_figure(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path) -> None:
    """Plot ROC curve using P(PNEUMONIA); area under curve equals ROC-AUC for binary problems."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        print("Skipping ROC curve plot: need both NORMAL and PNEUMONIA in test labels.")
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance (AUC = 0.5)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic — Test Set")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC curve to: {save_path}")


def plot_pr_curve_figure(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path) -> None:
    """Plot precision–recall curve; average precision summarizes the curve for the positive class."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        print("Skipping PR curve plot: need both NORMAL and PNEUMONIA in test labels.")
        return
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, lw=2, label=f"PR (AP = {ap:.4f})")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("Recall (PNEUMONIA)")
    plt.ylabel("Precision (PNEUMONIA)")
    plt.title("Precision–Recall Curve — Test Set")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved precision–recall curve to: {save_path}")


def plot_training_accuracy(history: tf.keras.callbacks.History, save_path: Path) -> None:
    """Plot training vs validation accuracy from Keras history."""
    h = history.history
    epochs = range(1, len(h.get("accuracy", [])) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h.get("accuracy", []), label="Training Accuracy")
    plt.plot(epochs, h.get("val_accuracy", []), label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved accuracy plot to: {save_path}")


def plot_training_loss(history: tf.keras.callbacks.History, save_path: Path) -> None:
    """Plot training vs validation loss from Keras history."""
    h = history.history
    epochs = range(1, len(h.get("loss", [])) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h.get("loss", []), label="Training Loss")
    plt.plot(epochs, h.get("val_loss", []), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved loss plot to: {save_path}")


def denormalize_resnet_caffe(images: np.ndarray) -> np.ndarray:
    """
    Invert ResNet50 caffe-style preprocess_input for display (RGB in [0, 1]).
    test_ds images are float in [0, 255] before preprocess; this reverses that pipeline for imshow.
    """
    x = images.astype(np.float32).copy()
    x[..., 0] += 103.939
    x[..., 1] += 116.779
    x[..., 2] += 123.68
    x = x[..., ::-1]
    x /= 255.0
    return np.clip(x, 0.0, 1.0)


def save_sample_prediction_figures(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    predictions_dir: Path,
    num_samples: int = 5,
) -> None:
    """
    Take one batch from the test loader, predict, and save figures showing image, true label, and prediction.
    Saves at least 3 images (default 5) as sample_1.png, ...
    """
    for images, labels in test_ds.take(1):
        batch_x = images.numpy()
        batch_y = labels.numpy().ravel().astype(int)
        probs = model.predict(images, verbose=0).ravel()
        preds = (probs >= 0.5).astype(int)
        break
    else:
        print("Warning: empty test set; skipping sample prediction figures.")
        return

    n = min(num_samples, batch_x.shape[0])
    display_rgb = denormalize_resnet_caffe(batch_x)

    for i in range(n):
        plt.figure(figsize=(5, 5))
        plt.imshow(display_rgb[i])
        plt.axis("off")
        true_name = CLASS_NAMES[batch_y[i]]
        pred_name = CLASS_NAMES[preds[i]]
        conf = probs[i] if preds[i] == 1 else 1.0 - probs[i]
        plt.title(f"True: {true_name} | Pred: {pred_name}\nP(PNEUMONIA)={probs[i]:.3f}")
        out_path = predictions_dir / f"sample_{i + 1}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved sample prediction figure: {out_path} (confidence ~ {conf:.3f})")


def run_evaluation_and_visuals(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    history: tf.keras.callbacks.History,
    output_paths: dict[str, Path],
) -> None:
    """After training: metrics, report, confusion matrix, ROC/PR curves, history plots, sample predictions."""
    print("\nEvaluating on test set (detailed metrics and figures)...")
    y_true, y_pred, y_prob = collect_test_predictions(model, test_ds)
    print_and_save_metrics(
        y_true,
        y_pred,
        y_prob,
        output_paths["metrics_txt"],
        output_paths["classification_report_txt"],
    )
    plot_confusion_matrix_figure(y_true, y_pred, output_paths["confusion_matrix_plot"])
    plot_roc_curve_figure(y_true, y_prob, output_paths["roc_curve_plot"])
    plot_pr_curve_figure(y_true, y_prob, output_paths["pr_curve_plot"])
    plot_training_accuracy(history, output_paths["accuracy_plot"])
    plot_training_loss(history, output_paths["loss_plot"])
    save_sample_prediction_figures(
        model,
        test_ds,
        output_paths["predictions_dir"],
        num_samples=5,
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_root = resolve_dataset_root(project_root)
    output_paths = ensure_results_structure(project_root)

    print(f"Using dataset root: {data_root}")
    print(f"Results will be saved under: {output_paths['base']}")

    all_image_paths, all_labels = collect_labeled_image_paths(data_root)
    (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        test_paths,
        test_labels,
    ) = create_stratified_splits(all_image_paths, all_labels)

    train_count = len(train_paths)
    val_count = len(val_paths)
    test_count = len(test_paths)
    total_count = train_count + val_count + test_count
    if total_count == 0:
        raise ValueError("No images found in train/val/test folders.")

    train_pct = (train_count / total_count) * 100
    val_pct = (val_count / total_count) * 100
    test_pct = (test_count / total_count) * 100
    print(
        "Data split -> "
        f"Train: {train_count} ({train_pct:.2f}%), "
        f"Val: {val_count} ({val_pct:.2f}%), "
        f"Test: {test_count} ({test_pct:.2f}%)"
    )
    print("Split strategy -> stratified random split across all available images (target 80/10/10).")
    save_data_split_summary(
        data_root,
        train_count,
        val_count,
        test_count,
        output_paths["data_split_summary_txt"],
    )
    save_results_readme(output_paths, data_root, train_count, val_count, test_count)

    train_ds = make_dataset_from_paths(train_paths, train_labels, shuffle=True)
    val_ds = make_dataset_from_paths(val_paths, val_labels, shuffle=False)
    test_ds = make_dataset_from_paths(test_paths, test_labels, shuffle=False)

    model = build_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(project_root / "best_pneumonia_resnet50.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Quick scalar test loss/accuracy from Keras (matches training metric definitions)
    print("\nEvaluating on test set (Keras evaluate)...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    run_evaluation_and_visuals(model, test_ds, history, output_paths)

    print(f"\nBest model weights: {project_root / 'best_pneumonia_resnet50.keras'}")
    print(f"All evaluation artifacts: {output_paths['base']}")


if __name__ == "__main__":
    main()
