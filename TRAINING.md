# Pneumonia Model Training (TensorFlow)

This project trains a binary classifier (NORMAL vs PNEUMONIA) using `ResNet50` as a feature extractor and a small classification head.

## 1) Dataset folder structure

`train.py` expects your dataset to be available under a folder named `chest_xray` **inside the project root**:

```
<project root>/
  chest_xray/
    train/
      NORMAL/
      PNEUMONIA/
    val/
      NORMAL/
      PNEUMONIA/
    test/
      NORMAL/
      PNEUMONIA/
```

Notes:
- The code also supports an extra nesting level: `chest_xray/chest_xray/` (it will auto-detect it).
- Image extensions supported by the scripts include: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`.

## 2) Start training manually (PowerShell)

1. Open PowerShell.
2. Go to your project folder (the one that contains `train.py`).
3. (Recommended) Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Run training + evaluation:

```powershell
python .\train.py
```

## 3) What you will get after training

After `train.py` finishes, it saves:
- Best model weights:
  - `best_pneumonia_resnet50.keras`
- Results and figures:
  - `results/metrics/metrics.txt` (headline metrics)
  - `results/metrics/classification_report.txt` (full report)
  - `results/plots/*.png` (accuracy/loss curves, confusion matrix, ROC curve, PR curve)
  - `results/predictions/sample_1.png` to `sample_5.png` (sample predictions)
  - `results/data_info/data_split_summary.txt` (split counts)
  - `results/README.md` (summary of the generated artifacts)

