# Problem Set 01: Chest X-Ray Classification using CNN

## Problem Statement

Develop a **Convolutional Neural Network (CNN)** model that classifies chest X-ray images into two categories: **Pneumonia** and **Normal**. The dataset contains 5,863 JPEG X-ray images (anterior-posterior view) from paediatric patients aged 1-5 years.

## Dataset

- **Total Images:** 5,863 JPEG files
- **Classes:** 2 (NORMAL, PNEUMONIA)
- **Structure:** `train/`, `test/`, `val/` folders, each with `NORMAL/` and `PNEUMONIA/` subfolders
- **Source:** Chest X-rays from paediatric patients at a renowned hospital

## Approach & Methodology

### 1. Data Exploration
- Analyzed class distribution across train, test, and validation splits
- Visualized sample images from each class
- Identified significant class imbalance (Pneumonia images outnumber Normal)

### 2. Data Preprocessing & Augmentation
- **Rescaling:** Pixel values normalized to [0, 1]
- **Training Augmentation** (to improve generalization and handle imbalance):
  - Random rotation (±20°)
  - Width/height shift (±15%)
  - Shear transformation (10%)
  - Zoom (±15%)
  - Horizontal flip
  - Brightness adjustment (0.8-1.2)
- **Validation/Test:** Only rescaling (no augmentation)
- **Image Size:** 150×150 pixels

### 3. CNN Architecture
A custom CNN model with 4 convolutional blocks:

```
Input (150×150×3)
    │
    ├── Conv Block 1: Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
    ├── Conv Block 2: Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
    ├── Conv Block 3: Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
    ├── Conv Block 4: Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
    │
    ├── Global Average Pooling
    ├── Dense(256) → BatchNorm → Dropout(0.5)
    ├── Dense(128) → BatchNorm → Dropout(0.5)
    └── Dense(1, sigmoid) → Output (Pneumonia/Normal)
```

**Key design choices:**
- **BatchNormalization:** Stabilizes training, allows higher learning rates
- **GlobalAveragePooling2D:** Reduces parameters vs Flatten, decreases overfitting
- **Dropout (0.25-0.5):** Regularization against overfitting
- **Binary output:** Sigmoid activation for binary classification

### 4. Training Strategy
- **Optimizer:** Adam (learning rate = 0.0001)
- **Loss:** Binary Cross-Entropy
- **Class Weights:** Applied to handle Pneumonia/Normal imbalance
- **Callbacks:**
  - EarlyStopping (patience=7, restores best weights)
  - ReduceLROnPlateau (reduces LR by 0.5 when val_loss plateaus for 3 epochs)
  - ModelCheckpoint (saves best model based on val_accuracy)
- **Epochs:** Up to 25 (with early stopping)

### 5. Evaluation Metrics
- Accuracy
- Precision, Recall, F1-Score (per class)
- Confusion Matrix
- ROC Curve + AUC Score
- Precision-Recall Curve

## How to Run

### Prerequisites
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn
```

### Steps
1. Download and extract the chest X-ray dataset
2. Place the extracted folder (containing `train/`, `test/`, `val/`) in this directory
3. Update `DATASET_DIR` in the script if needed
4. Run the script:
```bash
python chest_xray_cnn.py
```
5. Results (plots, metrics, model) will be saved in the `results/` folder

### For Google Colab
```python
# Upload the dataset or mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Update DATASET_DIR path accordingly
DATASET_DIR = '/content/drive/MyDrive/chest_xray'

# Then run all cells
```

## Output Files
- `results/dataset_distribution.png` — Class distribution across splits
- `results/sample_images.png` — Sample X-ray images
- `results/training_history.png` — Accuracy and loss curves
- `results/confusion_matrix.png` — Test set confusion matrix
- `results/roc_curve.png` — ROC curve with AUC
- `results/precision_recall_curve.png` — Precision-Recall curve
- `results/classification_report.txt` — Detailed metrics
- `results/best_model.keras` — Saved model weights

## Findings

The CNN model effectively distinguishes between Pneumonia and Normal X-ray images. Key observations:
- Data augmentation helps mitigate overfitting on the relatively small dataset
- Class weighting addresses the significant imbalance in the training set
- The model achieves strong recall for Pneumonia detection, which is critical in a medical context (minimizing false negatives)
- BatchNormalization and Dropout provide effective regularization

## Technologies Used
- Python 3.x
- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- Scikit-learn (evaluation metrics)
