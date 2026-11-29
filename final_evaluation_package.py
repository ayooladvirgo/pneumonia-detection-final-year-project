"""
Generate final evaluation package artifacts for pneumonia detection model.

Artifacts:
1) classification_report.txt
2) confusion_matrix.png
3) precision_recall_curve.png
4) roc_curve.png
5) confidence_curves.png (precision/recall/F1 vs confidence threshold)
6) sample_1.png, sample_2.png, sample_3.png
7) final_results.zip containing all files above
"""

from __future__ import annotations

import argparse
import random
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

from pneumonia_model import IMG_SIZE


CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
THRESHOLDS = np.linspace(0.0, 1.0, 201)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create final pneumonia evaluation package.")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to trained Keras model (.keras/.h5).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("chest_xray"),
        help="Dataset root containing test/NORMAL and test/PNEUMONIA folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("final_results"),
        help="Directory where final artifacts are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling test images.",
    )
    return parser.parse_args()


def resolve_dataset_root(data_root: Path) -> Path:
    candidates = [
        data_root,
        data_root / "chest_xray",
    ]
    for candidate in candidates:
        if (candidate / "test" / "NORMAL").exists() and (candidate / "test" / "PNEUMONIA").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find dataset root. Expected test/NORMAL and test/PNEUMONIA directories."
    )


def collect_test_image_paths(data_root: Path) -> tuple[list[Path], np.ndarray]:
    test_dir = data_root / "test"
    image_paths: list[Path] = []
    labels: list[int] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = test_dir / class_name
        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                image_paths.append(image_path)
                labels.append(class_idx)
    if not image_paths:
        raise ValueError("No images found in test/NORMAL and test/PNEUMONIA.")
    return image_paths, np.asarray(labels, dtype=np.int32)


def load_image_for_model(image_path: Path) -> np.ndarray:
    image = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    image_array = img_to_array(image).astype(np.float32)
    image_array = preprocess_input(image_array)
    return image_array


def load_image_for_display(image_path: Path) -> np.ndarray:
    image = load_img(image_path)
    image_array = img_to_array(image).astype(np.float32) / 255.0
    return np.clip(image_array, 0.0, 1.0)


def run_inference(model: tf.keras.Model, image_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    batch = np.stack([load_image_for_model(p) for p in image_paths], axis=0)
    y_prob = model.predict(batch, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    return y_pred, y_prob


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> str:
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\n--- Classification Report ---")
    print(report)
    output_path.write_text(report + "\n", encoding="utf-8")
    return report


def save_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.savefig(output_path, dpi=1200, bbox_inches="tight")
    plt.close(fig)


def save_precision_recall_curve(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, lw=2, label="Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.savefig(output_path, dpi=1200, bbox_inches="tight")
    plt.close()


def save_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path) -> None:
    if len(np.unique(y_true)) < 2:
        plt.figure(figsize=(6, 5))
        plt.text(0.5, 0.5, "ROC curve unavailable:\nOnly one class present in test labels.", ha="center")
        plt.axis("off")
        plt.savefig(output_path, dpi=1200, bbox_inches="tight")
        plt.close()
        return

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.savefig(output_path, dpi=1200, bbox_inches="tight")
    plt.close()


def save_confidence_curves(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path) -> None:
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for threshold in THRESHOLDS:
        y_pred = (y_prob >= threshold).astype(int)
        precision_scores.append(precision_score(y_true, y_pred, zero_division=0))
        recall_scores.append(recall_score(y_true, y_pred, zero_division=0))
        f1_scores.append(f1_score(y_true, y_pred, zero_division=0))

    plt.figure(figsize=(7, 5))
    plt.plot(THRESHOLDS, precision_scores, label="Precision", lw=2)
    plt.plot(THRESHOLDS, recall_scores, label="Recall", lw=2)
    plt.plot(THRESHOLDS, f1_scores, label="F1 Score", lw=2)
    plt.xlabel("Confidence Threshold")
    plt.ylabel("Score")
    plt.title("Precision, Recall, and F1 vs Confidence Threshold")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.savefig(output_path, dpi=1200, bbox_inches="tight")
    plt.close()


def save_sample_images(
    image_paths: list[Path],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_dir: Path,
    seed: int,
) -> list[Path]:
    indices = list(range(len(image_paths)))
    random.Random(seed).shuffle(indices)
    chosen = indices[: min(3, len(indices))]
    saved_files: list[Path] = []

    for i, idx in enumerate(chosen, start=1):
        image = load_image_for_display(image_paths[idx])
        true_label = CLASS_NAMES[int(y_true[idx])]
        pred_label = CLASS_NAMES[int(y_pred[idx])]
        prob = float(y_prob[idx])

        fig = plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.axis("off")
        plt.title(f"Sample {i}\nActual: {true_label} | Predicted: {pred_label} | P(PNEUMONIA)={prob:.3f}")
        out_path = output_dir / f"sample_{i}.png"
        plt.savefig(out_path, dpi=1200, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(out_path)

    return saved_files


def create_zip(artifact_paths: list[Path], zip_path: Path, root_dir: Path) -> None:
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for artifact in artifact_paths:
            zf.write(artifact, arcname=artifact.relative_to(root_dir))


def main() -> None:
    args = parse_args()
    model_path = args.model_path.resolve()
    data_root = resolve_dataset_root(args.data_root.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    image_paths, y_true = collect_test_image_paths(data_root)
    print(f"Found {len(image_paths)} test images.")
    y_pred, y_prob = run_inference(model, image_paths)

    report_path = output_dir / "classification_report.txt"
    confusion_path = output_dir / "confusion_matrix.png"
    pr_curve_path = output_dir / "precision_recall_curve.png"
    roc_curve_path = output_dir / "roc_curve.png"
    confidence_curve_path = output_dir / "confidence_curves.png"

    save_classification_report(y_true, y_pred, report_path)
    save_confusion_matrix_plot(y_true, y_pred, confusion_path)
    save_precision_recall_curve(y_true, y_prob, pr_curve_path)
    save_roc_curve(y_true, y_prob, roc_curve_path)
    save_confidence_curves(y_true, y_prob, confidence_curve_path)
    sample_paths = save_sample_images(image_paths, y_true, y_pred, y_prob, output_dir, args.seed)

    expected_sample_count = 3
    if len(sample_paths) < expected_sample_count:
        print(
            f"Warning: only {len(sample_paths)} sample image(s) saved because test set has fewer than {expected_sample_count} images."
        )

    artifact_paths = [report_path, confusion_path, pr_curve_path, roc_curve_path, confidence_curve_path]
    artifact_paths.extend(sample_paths)

    zip_path = output_dir / "final_results.zip"
    create_zip(artifact_paths, zip_path, output_dir)

    print("\nFinal evaluation package created successfully.")
    for p in artifact_paths:
        print(f"- {p}")
    print(f"- {zip_path}")


if __name__ == "__main__":
    main()
