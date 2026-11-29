"""
Generate predicted confidence distribution plot for test set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.utils import img_to_array, load_img

from pneumonia_model import IMG_SIZE


CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create confidence distribution visualization.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained model file.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("chest_xray"),
        help="Dataset root containing test/NORMAL and test/PNEUMONIA.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("predicted_confidence_distribution.png"),
        help="Output PNG file path.",
    )
    parser.add_argument(
        "--group-by",
        choices=["actual", "predicted"],
        default="actual",
        help="Group histogram by actual labels or predicted labels.",
    )
    return parser.parse_args()


def resolve_dataset_root(data_root: Path) -> Path:
    candidates = [data_root, data_root / "chest_xray"]
    for candidate in candidates:
        if (candidate / "test" / "NORMAL").exists() and (candidate / "test" / "PNEUMONIA").exists():
            return candidate
    raise FileNotFoundError("Could not find test/NORMAL and test/PNEUMONIA in provided data root.")


def collect_test_image_paths(data_root: Path) -> tuple[list[Path], np.ndarray]:
    image_paths: list[Path] = []
    labels: list[int] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = data_root / "test" / class_name
        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                image_paths.append(image_path)
                labels.append(class_idx)
    if not image_paths:
        raise ValueError("No test images found.")
    return image_paths, np.asarray(labels, dtype=np.int32)


def load_image_for_model(image_path: Path) -> np.ndarray:
    image = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    image_array = img_to_array(image).astype(np.float32)
    return preprocess_input(image_array)


def main() -> None:
    args = parse_args()
    model_path = args.model_path.resolve()
    data_root = resolve_dataset_root(args.data_root.resolve())
    output_path = args.output_path.resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    image_paths, y_true = collect_test_image_paths(data_root)
    batch = np.stack([load_image_for_model(p) for p in image_paths], axis=0)

    model = tf.keras.models.load_model(model_path)
    y_prob = model.predict(batch, verbose=0).ravel()

    y_pred = (y_prob >= 0.5).astype(int)
    if args.group_by == "predicted":
        normal_probs = y_prob[y_pred == 0]
        pneumonia_probs = y_prob[y_pred == 1]
        normal_label = "Predicted NORMAL"
        pneumonia_label = "Predicted PNEUMONIA"
        title_prefix = "Predicted-Class"
    else:
        normal_probs = y_prob[y_true == 0]
        pneumonia_probs = y_prob[y_true == 1]
        normal_label = "Actual NORMAL"
        pneumonia_label = "Actual PNEUMONIA"
        title_prefix = "Actual-Class"

    plt.figure(figsize=(7, 5))
    bins = np.linspace(0.0, 1.0, 31)
    plt.hist(normal_probs, bins=bins, alpha=0.65, label=normal_label, color="#1f77b4")
    plt.hist(pneumonia_probs, bins=bins, alpha=0.65, label=pneumonia_label, color="#d62728")
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Decision Threshold (0.5)")
    plt.title(f"{title_prefix} Confidence Distribution (P(PNEUMONIA))")
    plt.xlabel("Predicted Confidence")
    plt.ylabel("Number of Test Images")
    plt.xlim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=1200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
