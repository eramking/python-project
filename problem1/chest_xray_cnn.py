"""
Problem Set 01: Chest X-Ray Classification using CNN
=====================================================
Task: Classify chest X-ray images as Pneumonia or Normal using a
Convolutional Neural Network (CNN).

Dataset: 5,863 JPEG X-Ray images (Pneumonia & Normal)
         Organized into train/, test/, val/ with subfolders per class.

Author: [Your Name]
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Deep Learning
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Evaluation
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score, accuracy_score
)

import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. CONFIGURATION
# ============================================================
# UPDATE THIS PATH to where you extracted the dataset
DATASET_DIR = 'chest_xray'  # should contain train/, test/, val/

TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
TEST_DIR = os.path.join(DATASET_DIR, 'test')
VAL_DIR = os.path.join(DATASET_DIR, 'val')

IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.0001

# Class labels
CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

# Create output directory for results
os.makedirs('results', exist_ok=True)

# ============================================================
# 2. DATASET EXPLORATION
# ============================================================
def explore_dataset():
    """Explore and visualize the dataset distribution."""
    print("=" * 60)
    print("DATASET EXPLORATION")
    print("=" * 60)
    
    splits = {'Train': TRAIN_DIR, 'Test': TEST_DIR, 'Validation': VAL_DIR}
    split_counts = {}
    
    for split_name, split_dir in splits.items():
        if not os.path.exists(split_dir):
            print(f"WARNING: {split_dir} not found!")
            continue
        normal_count = len(os.listdir(os.path.join(split_dir, 'NORMAL')))
        pneumonia_count = len(os.listdir(os.path.join(split_dir, 'PNEUMONIA')))
        total = normal_count + pneumonia_count
        split_counts[split_name] = {'NORMAL': normal_count, 'PNEUMONIA': pneumonia_count, 'Total': total}
        
        print(f"\n{split_name} Set:")
        print(f"  NORMAL:    {normal_count} images ({normal_count/total*100:.1f}%)")
        print(f"  PNEUMONIA: {pneumonia_count} images ({pneumonia_count/total*100:.1f}%)")
        print(f"  Total:     {total} images")
    
    # Visualize distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ['#20808D', '#A84B2F']
    
    for idx, (split_name, counts) in enumerate(split_counts.items()):
        bars = axes[idx].bar(
            ['Normal', 'Pneumonia'], 
            [counts['NORMAL'], counts['PNEUMONIA']],
            color=colors, edgecolor='white', linewidth=1.5
        )
        axes[idx].set_title(f'{split_name} Set Distribution', fontsize=13, fontweight='bold')
        axes[idx].set_ylabel('Number of Images')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height + 20,
                          f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/dataset_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nDataset distribution plot saved to results/dataset_distribution.png")
    
    return split_counts


def visualize_samples():
    """Display sample images from each class."""
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    fig.suptitle('Sample Chest X-Ray Images', fontsize=16, fontweight='bold', y=1.02)
    
    for row, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(TRAIN_DIR, class_name)
        if not os.path.exists(class_dir):
            continue
        images = os.listdir(class_dir)[:5]
        for col, img_name in enumerate(images):
            img_path = os.path.join(class_dir, img_name)
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            axes[row][col].imshow(img, cmap='gray')
            axes[row][col].axis('off')
            if col == 0:
                axes[row][col].set_ylabel(class_name, fontsize=12, fontweight='bold', rotation=0, labelpad=80)
    
    plt.tight_layout()
    plt.savefig('results/sample_images.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Sample images saved to results/sample_images.png")


# ============================================================
# 3. DATA PREPROCESSING & AUGMENTATION
# ============================================================
def prepare_data_generators():
    """
    Create data generators with augmentation for training,
    and simple rescaling for validation and test sets.
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING & AUGMENTATION")
    print("=" * 60)
    
    # Training data: augmentation to improve generalization & handle class imbalance
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Validation and Test data: only rescaling (no augmentation)
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASS_NAMES,
        shuffle=True,
        seed=42
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASS_NAMES,
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=CLASS_NAMES,
        shuffle=False
    )
    
    print(f"\nTraining samples:   {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples:       {test_generator.samples}")
    print(f"Class indices:      {train_generator.class_indices}")
    
    return train_generator, val_generator, test_generator


# ============================================================
# 4. CNN MODEL ARCHITECTURE
# ============================================================
def build_cnn_model():
    """
    Build a custom CNN model for binary classification.
    
    Architecture:
    - 4 Convolutional blocks (Conv2D -> BatchNorm -> MaxPool -> Dropout)
    - Global Average Pooling
    - Dense layers with dropout for regularization
    - Sigmoid output for binary classification
    """
    print("\n" + "=" * 60)
    print("CNN MODEL ARCHITECTURE")
    print("=" * 60)
    
    model = Sequential([
        # Input
        Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        
        # Block 1: 32 filters
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 2: 64 filters
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 3: 128 filters
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Block 4: 256 filters
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Global Average Pooling instead of Flatten (reduces overfitting)
        GlobalAveragePooling2D(),
        
        # Dense layers
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        
        # Output layer (binary: Pneumonia or Normal)
        Dense(1, activation='sigmoid')
    ])
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model


# ============================================================
# 5. MODEL TRAINING
# ============================================================
def train_model(model, train_gen, val_gen):
    """Train the CNN with callbacks for early stopping and LR scheduling."""
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    # Handle class imbalance with class weights
    total_train = train_gen.samples
    class_counts = np.bincount(train_gen.classes)
    class_weight = {
        0: total_train / (2 * class_counts[0]),
        1: total_train / (2 * class_counts[1])
    }
    print(f"Class weights: {class_weight}")
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss', 
            patience=7, 
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=3, 
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            'results/best_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


# ============================================================
# 6. TRAINING HISTORY VISUALIZATION
# ============================================================
def plot_training_history(history):
    """Plot training and validation accuracy/loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], color='#20808D', linewidth=2, label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], color='#A84B2F', linewidth=2, label='Validation Accuracy')
    ax1.set_title('Model Accuracy Over Epochs', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(history.history['loss'], color='#20808D', linewidth=2, label='Training Loss')
    ax2.plot(history.history['val_loss'], color='#A84B2F', linewidth=2, label='Validation Loss')
    ax2.set_title('Model Loss Over Epochs', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Training history plot saved to results/training_history.png")


# ============================================================
# 7. MODEL EVALUATION
# ============================================================
def evaluate_model(model, test_gen):
    """Comprehensive evaluation on the test set."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 60)
    
    # Predict
    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    y_true = test_gen.classes
    
    # Overall metrics
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=0)
    print(f"\nTest Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"F1 Score:      {f1_score(y_true, y_pred):.4f}")
    
    # Classification Report
    print("\nClassification Report:")
    print("-" * 50)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print(report)
    
    # Save report to file
    with open('results/classification_report.txt', 'w') as f:
        f.write("Chest X-Ray Classification - Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test Loss:     {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"F1 Score:      {f1_score(y_true, y_pred):.4f}\n\n")
        f.write(report)
    
    return y_true, y_pred, y_pred_prob


def plot_confusion_matrix(y_true, y_pred):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        linewidths=1, linecolor='white',
        annot_kws={'size': 16, 'fontweight': 'bold'},
        ax=ax
    )
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Actual Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    # Add accuracy annotation
    total = cm.sum()
    correct = np.trace(cm)
    ax.text(0.5, -0.12, f'Overall Accuracy: {correct/total:.2%}',
            ha='center', va='top', transform=ax.transAxes, fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Confusion matrix saved to results/confusion_matrix.png")


def plot_roc_curve(y_true, y_pred_prob):
    """Plot ROC curve with AUC score."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#20808D', linewidth=2.5, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.15, color='#20808D')
    
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, fontweight='bold')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved (AUC = {roc_auc:.4f})")
    
    return roc_auc


def plot_precision_recall_curve(y_true, y_pred_prob):
    """Plot Precision-Recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_prob)
    pr_auc = auc(recall, precision)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='#A84B2F', linewidth=2.5, label=f'PR Curve (AUC = {pr_auc:.4f})')
    ax.fill_between(recall, precision, alpha=0.15, color='#A84B2F')
    
    ax.set_title('Precision-Recall Curve', fontsize=13, fontweight='bold')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.legend(loc='lower left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    plt.savefig('results/precision_recall_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall curve saved (AUC = {pr_auc:.4f})")


# ============================================================
# 8. MAIN EXECUTION PIPELINE
# ============================================================
def main():
    """Execute the complete pipeline."""
    print("=" * 60)
    print("CHEST X-RAY CLASSIFICATION USING CNN")
    print("Pneumonia vs Normal Detection")
    print("=" * 60)
    
    # Check GPU availability
    print(f"\nTensorFlow version: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"GPU available: {len(gpus) > 0}")
    if gpus:
        print(f"GPU devices: {gpus}")
    
    # Step 1: Explore dataset
    split_counts = explore_dataset()
    
    # Step 2: Visualize samples
    visualize_samples()
    
    # Step 3: Prepare data generators
    train_gen, val_gen, test_gen = prepare_data_generators()
    
    # Step 4: Build CNN model
    model = build_cnn_model()
    
    # Step 5: Train model
    history = train_model(model, train_gen, val_gen)
    
    # Step 6: Plot training history
    plot_training_history(history)
    
    # Step 7: Evaluate on test set
    y_true, y_pred, y_pred_prob = evaluate_model(model, test_gen)
    
    # Step 8: Visualization of results
    plot_confusion_matrix(y_true, y_pred)
    roc_auc = plot_roc_curve(y_true, y_pred_prob)
    plot_precision_recall_curve(y_true, y_pred_prob)
    
    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"All results saved in the 'results/' directory.")
    print(f"Model saved as 'results/best_model.keras'")
    
    return model, history


if __name__ == '__main__':
    model, history = main()
