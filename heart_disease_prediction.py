"""
Heart Disease Prediction Model
This script builds and trains a machine learning model to predict heart disease
using logistic regression and other ML algorithms.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===================== DATA LOADING =====================
def load_data(file_path):
    """Load heart disease dataset from CSV file"""
    df = pd.read_csv(file_path)
    print("Dataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())
    return df

# ===================== DATA EXPLORATION =====================
def explore_data(df):
    """Explore and visualize the dataset"""
    print("\n" + "="*50)
    print("DATA EXPLORATION")
    print("="*50)
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    print("\nTarget variable distribution:")
    print(df.iloc[:, -1].value_counts())
    
    # Visualize target distribution
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    df.iloc[:, -1].value_counts().plot(kind='bar')
    plt.title('Target Variable Distribution')
    plt.xlabel('Class')
    plt.ylabel('Count')
    
    plt.subplot(1, 2, 2)
    df.iloc[:, -1].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Target Variable Percentage')
    
    plt.tight_layout()
    plt.savefig('target_distribution.png')
    print("\nTarget distribution plot saved as 'target_distribution.png'")

# ===================== DATA PREPROCESSING =====================
def preprocess_data(df):
    """Preprocess the data for model training"""
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    # Separate features and target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Handle missing values if any
    if X.isnull().sum().sum() > 0:
        print("\nHandling missing values...")
        X = X.fillna(X.mean())
    
    # Remove duplicate rows if any
    initial_shape = X.shape[0]
    X = X.drop_duplicates()
    y = y[X.index]
    print(f"\nRemoved {initial_shape - X.shape[0]} duplicate rows")
    
    return X, y

# ===================== FEATURE SCALING =====================
def scale_features(X_train, X_test):
    """Scale features using StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

# ===================== MODEL TRAINING =====================
def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance"""
    print("\n" + "="*50)
    print("MODEL TRAINING")
    print("="*50)
    
    results = {}
    
    # Logistic Regression
    print("\n1. Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test)[:, 1])
    results['Logistic Regression'] = {
        'model': lr_model,
        'accuracy': lr_accuracy,
        'auc': lr_auc,
        'predictions': lr_pred
    }
    print(f"   Accuracy: {lr_accuracy:.4f}")
    print(f"   AUC Score: {lr_auc:.4f}")
    
    # Random Forest
    print("\n2. Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])
    results['Random Forest'] = {
        'model': rf_model,
        'accuracy': rf_accuracy,
        'auc': rf_auc,
        'predictions': rf_pred
    }
    print(f"   Accuracy: {rf_accuracy:.4f}")
    print(f"   AUC Score: {rf_auc:.4f}")
    
    return results

# ===================== MODEL EVALUATION =====================
def evaluate_models(results, y_test):
    """Evaluate and compare all models"""
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    for model_name, model_data in results.items():
        print(f"\n{model_name}:")
        print("-" * 40)
        print(f"Accuracy: {model_data['accuracy']:.4f}")
        print(f"AUC Score: {model_data['auc']:.4f}")
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, model_data['predictions'])
        print(cm)
        
        print("\nClassification Report:")
        print(classification_report(y_test, model_data['predictions']))

# ===================== VISUALIZATION =====================
def plot_confusion_matrices(results, y_test):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, len(results), figsize=(15, 4))
    
    for idx, (model_name, model_data) in enumerate(results.items()):
        cm = confusion_matrix(y_test, model_data['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
        axes[idx].set_title(f'{model_name}\nAccuracy: {model_data["accuracy"]:.4f}')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png')
    print("Confusion matrices plot saved as 'confusion_matrices.png'")

def plot_roc_curves(results, X_test, y_test):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 6))
    
    for model_name, model_data in results.items():
        model = model_data['model']
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC: {model_data["auc"]:.4f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig('roc_curves.png')
    print("ROC curves plot saved as 'roc_curves.png'")

def plot_feature_importance(results, feature_names):
    """Plot feature importance for Random Forest model"""
    rf_model = results['Random Forest']['model']
    
    # Get feature importance
    importance = rf_model.feature_importances_
    indices = np.argsort(importance)[::-1][:10]  # Top 10 features
    
    plt.figure(figsize=(10, 6))
    plt.title('Top 10 Feature Importance (Random Forest)')
    plt.bar(range(len(indices)), importance[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Feature importance plot saved as 'feature_importance.png'")

# ===================== PREDICTION =====================
def predict_heart_disease(model, scaler, input_data):
    """
    Predict heart disease for new input
    
    Parameters:
    - model: trained model
    - scaler: fitted scaler
    - input_data: array of feature values
    
    Returns:
    - prediction: 1 (disease present) or 0 (no disease)
    - probability: probability of disease
    """
    input_scaled = scaler.transform([input_data])
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    return prediction, probability

# ===================== MAIN EXECUTION =====================
def main():
    print("="*50)
    print("HEART DISEASE PREDICTION MODEL")
    print("="*50)
    
    # Load data
    df = load_data('heart_disease.csv')  # Replace with your dataset path
    
    # Explore data
    explore_data(df)
    
    # Preprocess data
    X, y = preprocess_data(df)
    
    # Split data into training and testing sets (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Train models
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Evaluate models
    evaluate_models(results, y_test)
    
    # Visualizations
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, X_test_scaled, y_test)
    plot_feature_importance(results, X.columns)
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE!")
    print("="*50)
    print("\nBest Model: Random Forest" if results['Random Forest']['accuracy'] > results['Logistic Regression']['accuracy'] else "Best Model: Logistic Regression")
    print("\nAll visualizations have been saved as PNG files.")
    
    return results, scaler, X.columns

if __name__ == "__main__":
    results, scaler, feature_names = main()
