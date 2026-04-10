# Problem Set 02: Bank Marketing - Term Deposit Prediction using Logistic Regression

## Problem Statement

A banking institution wants to predict whether a customer will **subscribe to a term deposit** (yes/no) based on their banking behaviour. The task is to build a **Logistic Regression** model using the Bank Marketing dataset containing 17 attributes covering customer demographics, account details, and campaign information.

## Dataset

- **Source:** Bank Marketing Data Set
- **Attributes:** 17 features
- **Target Variable:** `y` — whether the customer subscribed to a term deposit (yes/no)
- **Feature Types:** Mix of numerical (age, balance, duration, etc.) and categorical (job, marital, education, etc.)

## Approach & Methodology

### 1. Data Exploration
- Loaded and inspected dataset shape, types, and statistics
- Checked for missing values and data quality
- Analyzed target variable distribution (significant class imbalance — most customers did NOT subscribe)

### 2. Exploratory Data Analysis (EDA)
- **Target Distribution:** Visualized the yes/no split
- **Numerical Features:** Histograms showing distribution of age, balance, duration, campaign contacts, etc.
- **Categorical Features:** Stacked bar charts showing subscription rate across job types, marital status, education, etc.
- **Correlation Analysis:** Heatmap to identify relationships between numerical features

### 3. Data Preprocessing
- **Missing Value Handling:**
  - Replaced 'unknown' values with NaN
  - Filled categorical missing values with mode
  - Filled numerical missing values with median
- **Target Encoding:** Label encoded (yes=1, no=0)
- **Feature Encoding:** One-Hot Encoding for categorical variables (with `drop_first=True` to avoid multicollinearity)
- **Feature Scaling:** StandardScaler applied to normalize numerical features (important for Logistic Regression's gradient-based optimization)
- **Train-Test Split:** 80/20 stratified split (preserves class distribution)

### 4. Logistic Regression Model
- **Solver:** L-BFGS (efficient for binary classification)
- **Regularization:** C=1.0 (default, L2 regularization)
- **Class Weight:** `balanced` — automatically adjusts weights inversely proportional to class frequencies, handling the imbalanced dataset
- **Max Iterations:** 1000

### 5. Validation Strategy
- **5-Fold Stratified Cross-Validation** on the training set
- Metrics tracked: Accuracy, F1 Score, ROC AUC
- Ensures robust performance estimation

### 6. Evaluation Metrics
- Accuracy
- Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curve + AUC Score
- Precision-Recall Curve
- Feature Importance (model coefficients)

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Steps
1. Download the Bank Marketing dataset
2. Place the CSV file in this directory
3. Update `DATASET_PATH` in the script if needed (default: `bank.csv`)
4. Run the script:
```bash
python bank_marketing_logistic_regression.py
```
5. Results will be saved in the `results/` folder

### For Google Colab
```python
# Upload the CSV file
from google.colab import files
uploaded = files.upload()

# Or mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
DATASET_PATH = '/content/drive/MyDrive/bank.csv'

# Then run all cells
```

## Output Files
- `results/target_distribution.png` — Yes/No class distribution
- `results/numerical_distributions.png` — Feature distribution histograms
- `results/categorical_vs_target.png` — Categorical feature vs target analysis
- `results/correlation_heatmap.png` — Feature correlation matrix
- `results/confusion_matrix.png` — Test set confusion matrix
- `results/roc_curve.png` — ROC curve with AUC
- `results/precision_recall_curve.png` — Precision-Recall curve
- `results/feature_importance.png` — Top 15 feature coefficients
- `results/classification_report.txt` — Detailed metrics

## Findings

Key observations from the Logistic Regression analysis:
- The dataset has significant class imbalance (majority did not subscribe), which is handled via `class_weight='balanced'`
- Feature importance analysis reveals which factors most influence a customer's likelihood to subscribe to a term deposit
- Positive coefficients indicate features that increase subscription probability; negative coefficients decrease it
- The model provides interpretable results — each coefficient represents the log-odds change per unit increase in the feature
- Cross-validation confirms the model generalizes well across different data splits

## Why Logistic Regression?
- **Interpretable:** Coefficients directly explain feature impact on prediction
- **Efficient:** Fast training, no hyperparameter tuning required
- **Probabilistic:** Outputs probabilities, not just class labels
- **Baseline:** Serves as a strong baseline for binary classification before trying more complex models

## Technologies Used
- Python 3.x
- Pandas, NumPy
- Scikit-learn (Logistic Regression, preprocessing, evaluation)
- Matplotlib, Seaborn (visualization)
