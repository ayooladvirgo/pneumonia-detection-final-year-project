# Pneumonia Detection from Chest X-rays

A final-year project that classifies pediatric chest X-rays as **NORMAL** or **PNEUMONIA**. A frozen ImageNet ResNet50 extracts features, and a small dense head makes the binary decision. Training, evaluation plots, and sample predictions are produced by the Python scripts in this repository.

This is an academic research project. A qualified clinician should interpret any real clinical image.

## Problem

Pneumonia is a common lung infection, and chest radiography is one of the first tests used to look for it. Reading large numbers of X-rays takes time, and subtle cases are easy to miss. This project asks whether a convolutional neural network can separate normal studies from studies that show pneumonia on a public, labeled chest X-ray collection.

## Objectives

- Train a binary classifier on chest X-rays using transfer learning.
- Hold out a stratified test set (about 80% train, 10% validation, 10% test).
- Report accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Save training curves and example predictions so the results can be reviewed.

## Technologies

- Python 3.12
- TensorFlow / Keras (ResNet50, ImageNet weights)
- NumPy, scikit-learn, Matplotlib, Pillow
- Jupyter notebook in `notebooks/`

The saved weights are `best_pneumonia_resnet50.keras`.

## Dataset and licensing

The images follow the public **Chest X-Ray Images (Pneumonia)** collection published by Kermany, Zhang, and Goldbaum:

> Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, V2. https://doi.org/10.17632/rscbjbr9sj.2

That release is licensed under **CC BY 4.0**. Redistribution requires attribution to the original authors. A commonly used copy is the Kaggle dataset [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

The full image set is **not** in this repository. Filenames in the public release are study identifiers such as `IM-0001-0001.jpeg`. They are not patient names, and the example figures below do not show names or other direct identifiers. Download the dataset yourself and place it locally:

```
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

`train.py` also accepts one extra nesting level, `chest_xray/chest_xray/`.

This run used 5,856 images: 4,684 train (79.99%), 586 validation (10.01%), and 586 test (10.01%), stratified by class.

## Installation

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

The first training run downloads ImageNet weights for ResNet50.

## Usage

Train and evaluate. This writes `best_pneumonia_resnet50.keras` and the files under `results/`.

```powershell
python train.py
```

More detail on the training steps is in [TRAINING.md](TRAINING.md).

Rebuild the evaluation package (classification report, curves, and three sample images):

```powershell
python final_evaluation_package.py --model-path best_pneumonia_resnet50.keras --data-root chest_xray --output-dir results/REPORT
```

Plot the distribution of predicted pneumonia probabilities:

```powershell
python confidence_distribution_plot.py --model-path best_pneumonia_resnet50.keras --data-root chest_xray --output-path results/REPORT/predicted_confidence_distribution.png
```

Open `notebooks/pneumonia_detection.ipynb` to inspect the same pipeline. Use the project virtual environment as the notebook kernel. Full training is still `python train.py`.

## Project layout

```
README.md
requirements.txt
TRAINING.md
pneumonia_model.py          # ResNet50 model
train.py                     # train, evaluate, save results
dataset_split.py             # stratified 80/10/10 split helpers
final_evaluation_package.py  # report figures from a saved model
confidence_distribution_plot.py
notebooks/pneumonia_detection.ipynb
results/                     # metrics, plots, and sample predictions
```

## Prediction examples

Example test images with the true label, the predicted label, and the predicted probability of pneumonia.

Normal study predicted correctly:

![Normal chest X-ray predicted as normal](results/predictions/sample_1.png)

Pneumonia study predicted correctly:

![Pneumonia chest X-ray predicted as pneumonia](results/predictions/sample_4.png)

Further examples are `results/predictions/sample_2.png` through `sample_5.png`.

## Model performance

Scores are on the held-out test set (586 images). Precision, recall, and F1 below are for the **PNEUMONIA** class. Accuracy is overall accuracy.

| Metric | Score |
| --- | ---: |
| Accuracy | 0.9710 |
| Precision (pneumonia) | 0.9813 |
| Recall (pneumonia) | 0.9790 |
| F1-score (pneumonia) | 0.9801 |
| ROC-AUC | 0.9944 |
| Average precision | 0.9979 |

Class-wise scores:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| NORMAL | 0.9434 | 0.9494 | 0.9464 | 158 |
| PNEUMONIA | 0.9813 | 0.9790 | 0.9801 | 428 |
| Accuracy |  |  | 0.9710 | 586 |
| Macro average | 0.9623 | 0.9642 | 0.9632 | 586 |
| Weighted average | 0.9711 | 0.9710 | 0.9710 | 586 |

### Confusion matrix

![Confusion matrix on the test set](results/plots/confusion_matrix.png)

| Actual \ Predicted | NORMAL | PNEUMONIA |
| --- | ---: | ---: |
| NORMAL | 150 | 8 |
| PNEUMONIA | 9 | 419 |

### Training and threshold curves

![Training and validation accuracy](results/plots/accuracy_plot.png)

![Training and validation loss](results/plots/loss_plot.png)

![ROC curve](results/plots/roc_curve.png)

![Precision-recall curve](results/plots/pr_curve.png)

The text copies of these numbers are `results/metrics/metrics.txt` and `results/metrics/classification_report.txt`.

## Privacy

- No API keys, passwords, or private credentials are stored in this repository.
- Saved reports use the folder name `chest_xray` rather than a local absolute path.
- The raw dataset stays on your machine (see `.gitignore`). Only a few labeled example figures from the CC BY 4.0 collection are included, with attribution above.
- Do not add hospital images, names, dates of birth, or other patient identifiers to this public repository.
