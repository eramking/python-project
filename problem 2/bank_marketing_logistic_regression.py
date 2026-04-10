"""
Problem Set 02: Bank Marketing - Term Deposit Prediction using Logistic Regression
===================================================================================
Task: Predict whether a customer will subscribe to a term deposit (yes/no)
      based on their banking behaviour and demographics.

Dataset: Bank Marketing Data Set (17 attributes)
Model:   Logistic Regression

Author: [Your Name]
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing & Modeling
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Evaluation
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, f1_score, accuracy_score,
    roc_auc_score, precision_score, recall_score
)

import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. CONFIGURATION
# ============================================================
# UPDATE THIS PATH to the dataset file
DATASET_PATH = 'bank.csv'  # or 'bank-full.csv' depending on your file

# Create output directory
os.makedirs('results', exist_ok=True)

# Visualization settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
})

PALETTE = ['#20808D', '#A84B2F', '#1B474D', '#BCE2E7', '#944454', '#FFC553']

# ============================================================
# 2. DATA LOADING & EXPLORATION
# ============================================================
def load_and_explore_data(filepath):
    """Load dataset and perform initial exploration."""
    print("=" * 60)
    print("DATA LOADING & EXPLORATION")
    print("=" * 60)
    
    # Try different delimiters (the Bank dataset sometimes uses ';')
    try:
        df = pd.read_csv(filepath, sep=';')
        if df.shape[1] == 1:  # If only 1 column, try comma
            df = pd.read_csv(filepath, sep=',')
    except Exception:
        df = pd.read_csv(filepath)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of Records: {df.shape[0]}")
    print(f"Number of Features: {df.shape[1]}")
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Data Types ---")
    print(df.dtypes)
    
    print("\n--- Statistical Summary (Numerical) ---")
    print(df.describe())
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values found.")
    
    print("\n--- Target Variable Distribution ---")
    # The target column is typically 'y' or 'deposit'
    target_col = 'y' if 'y' in df.columns else 'deposit'
    print(df[target_col].value_counts())
    print(f"\nClass proportions:\n{df[target_col].value_counts(normalize=True)}")
    
    return df, target_col


def visualize_eda(df, target_col):
    """Perform and visualize Exploratory Data Analysis."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[target_col].value_counts()
    bars = ax.bar(counts.index, counts.values, color=PALETTE[:2], edgecolor='white', linewidth=1.5)
    ax.set_title(f'Target Variable Distribution ({target_col})', fontweight='bold')
    ax.set_ylabel('Count')
    ax.set_xlabel('Subscribed to Term Deposit')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 50,
               f'{int(height)}\n({height/len(df)*100:.1f}%)',
               ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/target_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Numerical features distribution
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    n_cols = min(len(numerical_cols), 8)
    if n_cols > 0:
        n_rows = (n_cols + 3) // 4
        fig, axes = plt.subplots(n_rows, 4, figsize=(18, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes.flatten()
        
        for idx, col in enumerate(numerical_cols[:8]):
            axes[idx].hist(df[col], bins=30, color='#20808D', edgecolor='white', alpha=0.8)
            axes[idx].set_title(col, fontweight='bold', fontsize=11)
            axes[idx].set_ylabel('Frequency')
        
        # Hide unused axes
        for idx in range(n_cols, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Distribution of Numerical Features', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('results/numerical_distributions.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # 3. Categorical features vs target
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != target_col]
    
    n_cat = min(len(categorical_cols), 6)
    if n_cat > 0:
        n_rows = (n_cat + 2) // 3
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else axes.flatten() if n_cat > 1 else [axes]
        
        for idx, col in enumerate(categorical_cols[:6]):
            ct = pd.crosstab(df[col], df[target_col], normalize='index') * 100
            ct.plot(kind='bar', stacked=True, ax=axes[idx], 
                   color=PALETTE[:2], edgecolor='white', linewidth=0.5)
            axes[idx].set_title(f'{col} vs {target_col}', fontweight='bold', fontsize=11)
            axes[idx].set_ylabel('Percentage (%)')
            axes[idx].legend(title=target_col, fontsize=9)
            axes[idx].tick_params(axis='x', rotation=45)
        
        for idx in range(n_cat, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Categorical Features vs Target', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('results/categorical_vs_target.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # 4. Correlation heatmap
    numerical_df = df.select_dtypes(include=[np.number])
    if len(numerical_df.columns) > 1:
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = numerical_df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
                   annot_kws={'size': 9})
        ax.set_title('Correlation Matrix (Numerical Features)', fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig('results/correlation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print("EDA visualizations saved to results/")


# ============================================================
# 3. DATA PREPROCESSING
# ============================================================
def preprocess_data(df, target_col):
    """
    Preprocess the data:
    - Handle missing/unknown values
    - Encode categorical variables
    - Scale numerical features
    - Split into train/test sets
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)
    
    df_processed = df.copy()
    
    # Replace 'unknown' with NaN and handle
    df_processed.replace('unknown', np.nan, inplace=True)
    
    # Fill missing categorical values with mode
    for col in df_processed.select_dtypes(include=['object']).columns:
        if df_processed[col].isnull().sum() > 0:
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)
            print(f"  Filled missing values in '{col}' with mode: {mode_val}")
    
    # Fill missing numerical values with median
    for col in df_processed.select_dtypes(include=[np.number]).columns:
        if df_processed[col].isnull().sum() > 0:
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"  Filled missing values in '{col}' with median: {median_val}")
    
    # Encode target variable
    print(f"\nEncoding target variable '{target_col}'...")
    le_target = LabelEncoder()
    df_processed[target_col] = le_target.fit_transform(df_processed[target_col])
    print(f"  Mapping: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")
    
    # Separate features and target
    X = df_processed.drop(columns=[target_col])
    y = df_processed[target_col]
    
    # Identify column types
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\nCategorical features ({len(categorical_cols)}): {categorical_cols}")
    print(f"Numerical features ({len(numerical_cols)}):   {numerical_cols}")
    
    # One-Hot Encode categorical features
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        print(f"\nAfter One-Hot Encoding: {X.shape[1]} features")
    
    # Train-Test Split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")
    print(f"\nTrain target distribution:\n{y_train.value_counts(normalize=True)}")
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), 
        columns=X_train.columns, 
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), 
        columns=X_test.columns, 
        index=X_test.index
    )
    
    print("\nFeature scaling applied (StandardScaler).")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


# ============================================================
# 4. LOGISTIC REGRESSION MODEL
# ============================================================
def build_and_train_model(X_train, y_train):
    """
    Build and train a Logistic Regression model.
    Uses cross-validation to estimate performance.
    """
    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION MODEL")
    print("=" * 60)
    
    # Build Logistic Regression model
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver='lbfgs',         # Good for binary classification
        C=1.0,                  # Regularization strength (inverse)
        class_weight='balanced', # Handle class imbalance
        verbose=0
    )
    
    # Cross-validation
    print("\nPerforming 5-Fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    
    print(f"\nCross-Validation Results (5-Fold):")
    print(f"  Accuracy:  {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})")
    print(f"  F1 Score:  {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
    print(f"  ROC AUC:   {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std():.4f})")
    
    # Train on full training set
    print("\nTraining on full training set...")
    model.fit(X_train, y_train)
    
    print("Model training complete.")
    
    return model, cv_accuracy, cv_f1, cv_roc_auc


# ============================================================
# 5. MODEL EVALUATION
# ============================================================
def evaluate_model(model, X_test, y_test, feature_names):
    """Comprehensive evaluation on the test set."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 60)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc_val = roc_auc_score(y_test, y_pred_prob)
    
    print(f"\nTest Set Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC AUC:   {roc_auc_val:.4f}")
    
    # Classification Report
    print("\nClassification Report:")
    print("-" * 50)
    report = classification_report(y_test, y_pred, target_names=['No (0)', 'Yes (1)'])
    print(report)
    
    # Save report
    with open('results/classification_report.txt', 'w') as f:
        f.write("Bank Marketing - Logistic Regression Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Accuracy:  {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1 Score:  {f1:.4f}\n")
        f.write(f"ROC AUC:   {roc_auc_val:.4f}\n\n")
        f.write(report)
    
    return y_pred, y_pred_prob


def plot_confusion_matrix(y_test, y_pred):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['No (0)', 'Yes (1)'],
        yticklabels=['No (0)', 'Yes (1)'],
        linewidths=1, linecolor='white',
        annot_kws={'size': 16, 'fontweight': 'bold'},
        ax=ax
    )
    ax.set_title('Confusion Matrix - Term Deposit Prediction', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=12)
    
    total = cm.sum()
    correct = np.trace(cm)
    ax.text(0.5, -0.12, f'Overall Accuracy: {correct/total:.2%}',
            ha='center', va='top', transform=ax.transAxes, fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Confusion matrix saved.")


def plot_roc_curve(y_test, y_pred_prob):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc_val = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#20808D', linewidth=2.5, label=f'Logistic Regression (AUC = {roc_auc_val:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.15, color='#20808D')
    
    ax.set_title('ROC Curve - Term Deposit Prediction', fontsize=13, fontweight='bold')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved (AUC = {roc_auc_val:.4f})")


def plot_precision_recall_curve(y_test, y_pred_prob):
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    pr_auc = auc(recall, precision)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='#A84B2F', linewidth=2.5, label=f'PR Curve (AUC = {pr_auc:.4f})')
    ax.fill_between(recall, precision, alpha=0.15, color='#A84B2F')
    
    ax.set_title('Precision-Recall Curve', fontsize=13, fontweight='bold')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/precision_recall_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall curve saved (AUC = {pr_auc:.4f})")


def plot_feature_importance(model, feature_names):
    """Plot top feature importances (coefficients)."""
    coefs = model.coef_[0]
    
    # Get top 15 features by absolute coefficient value
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Abs_Coefficient': np.abs(coefs)
    }).sort_values('Abs_Coefficient', ascending=False).head(15)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#20808D' if c > 0 else '#A84B2F' for c in feature_importance['Coefficient']]
    
    bars = ax.barh(
        range(len(feature_importance)), 
        feature_importance['Coefficient'].values,
        color=colors, edgecolor='white', linewidth=0.5
    )
    ax.set_yticks(range(len(feature_importance)))
    ax.set_yticklabels(feature_importance['Feature'].values, fontsize=10)
    ax.set_title('Top 15 Feature Importances (Logistic Regression Coefficients)', fontweight='bold')
    ax.set_xlabel('Coefficient Value')
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.invert_yaxis()
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#20808D', label='Positive (increases subscription probability)'),
        Patch(facecolor='#A84B2F', label='Negative (decreases subscription probability)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Feature importance plot saved.")
    
    # Print top features
    print("\nTop 15 Most Important Features:")
    print("-" * 50)
    for _, row in feature_importance.iterrows():
        direction = "+" if row['Coefficient'] > 0 else "-"
        print(f"  {direction} {row['Feature']:40s} = {row['Coefficient']:.4f}")


# ============================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================
def main():
    """Execute the complete pipeline."""
    print("=" * 60)
    print("BANK MARKETING - TERM DEPOSIT PREDICTION")
    print("Logistic Regression Model")
    print("=" * 60)
    
    # Step 1: Load and explore data
    df, target_col = load_and_explore_data(DATASET_PATH)
    
    # Step 2: EDA visualizations
    visualize_eda(df, target_col)
    
    # Step 3: Preprocess data
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df, target_col)
    
    # Step 4: Build and train model
    model, cv_acc, cv_f1, cv_auc = build_and_train_model(X_train, y_train)
    
    # Step 5: Evaluate model
    y_pred, y_pred_prob = evaluate_model(model, X_test, y_test, feature_names)
    
    # Step 6: Visualizations
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_pred_prob)
    plot_precision_recall_curve(y_test, y_pred_prob)
    plot_feature_importance(model, feature_names)
    
    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("All results saved in the 'results/' directory.")
    
    return model


if __name__ == '__main__':
    model = main()
