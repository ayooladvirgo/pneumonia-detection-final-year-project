"""
Dataset discovery and stratified train/val/test splitting.

Extracted from train.py: pools images from existing train/val/test class folders,
then builds an ~80/10/10 stratified split by label (NORMAL vs PNEUMONIA).
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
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

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=labels,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        stratify=temp_labels,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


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


def main() -> None:
    """Print split counts for the project dataset (same logic as training uses)."""
    project_root = Path(__file__).resolve().parent
    data_root = resolve_dataset_root(project_root)
    paths, labels = collect_labeled_image_paths(data_root)
    train_p, train_y, val_p, val_y, test_p, test_y = create_stratified_splits(paths, labels)
    n_train, n_val, n_test = len(train_p), len(val_p), len(test_p)
    total = n_train + n_val + n_test
    print(f"Dataset root: {data_root}")
    print(f"Total images: {total}")
    print(
        f"Train: {n_train} ({100 * n_train / total:.2f}%) — "
        f"Val: {n_val} ({100 * n_val / total:.2f}%) — "
        f"Test: {n_test} ({100 * n_test / total:.2f}%)"
    )
    print(f"Target ratio: {int(TRAIN_RATIO * 100)}/{int(VAL_RATIO * 100)}/{int(TEST_RATIO * 100)}")
    print(f"NORMAL in train: {np.sum(train_y == 0)}, PNEUMONIA in train: {np.sum(train_y == 1)}")


if __name__ == "__main__":
    main()
