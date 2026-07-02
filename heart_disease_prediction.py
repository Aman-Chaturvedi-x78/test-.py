"""
Heart Disease Prediction Model
This script builds and trains a machine learning model to predict heart disease
using logistic regression and random forest algorithms with the UCI Heart Disease Dataset.

Dataset columns:
- age: Age in years
- sex: Sex (1=male, 0=female)
- cp: Chest pain type (0-3)
- trestbps: Resting blood pressure (mm Hg)
- chol: Serum cholesterol (mg/dl)
- fbs: Fasting blood sugar > 120 mg/dl (1=true, 0=false)
- restecg: Resting electrocardiographic results (0-2)
- thalach: Maximum heart rate achieved
- exang: Exercise induced angina (1=yes, 0=no)
- oldpeak: ST depression induced by exercise
- slope: Slope of the ST segment (0-2)
- ca: Number of major vessels (0-4)
- thal: Thalassemia (0-3)
- target: Heart disease (1=yes, 0=no)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                           roc_auc_score, roc_curve, precision_score, recall_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ===================== DATA LOADING =====================
def load_data(file_path):
    """Load heart disease dataset from CSV file"""
    print("="*60)
    print("LOADING DATA")
    print("="*60)
    
    df = pd.read_csv(file_path)
    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Shape: {df.shape[0]} samples × {df.shape[1]} features")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nDataset Info:")
    print(df.info())
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found!")
    else:
        print(missing[missing > 0])
    
    return df

# ===================== DATA EXPLORATION =====================
def explore_data(df):
    """Explore and visualize the dataset"""
    print("\n" + "="*60)
    print("DATA EXPLORATION")
    print("="*60)
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    target_col = df.iloc[:, -1]
    print(f"\nTarget Variable Distribution:")
    print(target_col.value_counts().sort_index())
    print(f"\nTarget Proportions:")
    print(target_col.value_counts(normalize=True).sort_index())
    
    # Visualize target distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Count plot
    counts = target_col.value_counts().sort_index()
    axes[0].bar(['No Disease (0)', 'Disease (1)'], counts.values, color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Target Variable Distribution (Count)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Number of Samples')
    axes[0].set_ylim(0, max(counts.values) * 1.1)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # Pie chart
    colors = ['#2ecc71', '#e74c3c']
    axes[1].pie(counts.values, labels=['No Disease (0)', 'Disease (1)'], 
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title('Target Variable Distribution (Percentage)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('01_target_distribution.png', dpi=300, bbox_inches='tight')
    print("\n✓ Target distribution plot saved as '01_target_distribution.png'")
    plt.close()

# ===================== DATA PREPROCESSING =====================
def preprocess_data(df):
    """Preprocess the data for model training"""
    print("\n" + "="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    # Separate features and target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature names: {list(X.columns)}")
    
    # Handle missing values if any
    if X.isnull().sum().sum() > 0:
        print("\n⚠ Handling missing values...")
        X = X.fillna(X.mean())
        print("  Missing values filled with mean")
    
    # Remove duplicate rows if any
    initial_shape = X.shape[0]
    duplicates = X.duplicated().sum()
    if duplicates > 0:
        print(f"\n⚠ Removing {duplicates} duplicate rows")
        X = X.drop_duplicates().reset_index(drop=True)
        y = y[X.index]
    else:
        print("\n✓ No duplicate rows found")
    
    print(f"\n✓ Preprocessing complete!")
    print(f"  Final dataset shape: {X.shape}")
    
    return X, y

# ===================== FEATURE ANALYSIS =====================
def analyze_features(X, y):
    """Analyze feature correlations"""
    print("\n" + "="*60)
    print("FEATURE ANALYSIS")
    print("="*60)
    
    # Create correlation matrix with target
    data_with_target = X.copy()
    data_with_target['target'] = y
    correlation = data_with_target.corr()['target'].drop('target').sort_values(ascending=False)
    
    print("\nFeature Correlation with Target:")
    for feature, corr in correlation.items():
        print(f"  {feature:10s}: {corr:7.4f}")
    
    # Plot correlation
    plt.figure(figsize=(10, 6))
    correlation.plot(kind='barh', color=['#3498db' if x > 0 else '#e74c3c' for x in correlation.values])
    plt.title('Feature Correlation with Heart Disease Target', fontsize=12, fontweight='bold')
    plt.xlabel('Correlation Coefficient')
    plt.tight_layout()
    plt.savefig('02_feature_correlation.png', dpi=300, bbox_inches='tight')
    print("\n✓ Feature correlation plot saved as '02_feature_correlation.png'")
    plt.close()

# ===================== FEATURE SCALING =====================
def scale_features(X_train, X_test):
    """Scale features using StandardScaler"""
    print("\n" + "="*60)
    print("FEATURE SCALING")
    print("="*60)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n✓ Features scaled using StandardScaler")
    print(f"  Train set - Mean: {X_train_scaled.mean():.4f}, Std: {X_train_scaled.std():.4f}")
    print(f"  Test set  - Mean: {X_test_scaled.mean():.4f}, Std: {X_test_scaled.std():.4f}")
    
    return X_train_scaled, X_test_scaled, scaler

# ===================== MODEL TRAINING =====================
def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance"""
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    results = {}
    
    # Logistic Regression
    print("\n[1/2] Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_pred_proba = lr_model.predict_proba(X_test)[:, 1]
    
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_precision = precision_score(y_test, lr_pred)
    lr_recall = recall_score(y_test, lr_pred)
    lr_f1 = f1_score(y_test, lr_pred)
    lr_auc = roc_auc_score(y_test, lr_pred_proba)
    
    results['Logistic Regression'] = {
        'model': lr_model,
        'accuracy': lr_accuracy,
        'precision': lr_precision,
        'recall': lr_recall,
        'f1': lr_f1,
        'auc': lr_auc,
        'predictions': lr_pred,
        'predictions_proba': lr_pred_proba
    }
    print(f"   ✓ Accuracy:  {lr_accuracy:.4f}")
    print(f"   ✓ Precision: {lr_precision:.4f}")
    print(f"   ✓ Recall:    {lr_recall:.4f}")
    print(f"   ✓ F1-Score:  {lr_f1:.4f}")
    print(f"   ✓ AUC Score: {lr_auc:.4f}")
    
    # Random Forest
    print("\n[2/2] Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_precision = precision_score(y_test, rf_pred)
    rf_recall = recall_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_pred_proba)
    
    results['Random Forest'] = {
        'model': rf_model,
        'accuracy': rf_accuracy,
        'precision': rf_precision,
        'recall': rf_recall,
        'f1': rf_f1,
        'auc': rf_auc,
        'predictions': rf_pred,
        'predictions_proba': rf_pred_proba
    }
    print(f"   ✓ Accuracy:  {rf_accuracy:.4f}")
    print(f"   ✓ Precision: {rf_precision:.4f}")
    print(f"   ✓ Recall:    {rf_recall:.4f}")
    print(f"   ✓ F1-Score:  {rf_f1:.4f}")
    print(f"   ✓ AUC Score: {rf_auc:.4f}")
    
    return results

# ===================== MODEL EVALUATION =====================
def evaluate_models(results, y_test):
    """Evaluate and compare all models"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    for model_name, model_data in results.items():
        print(f"\n{'─'*60}")
        print(f"Model: {model_name}")
        print(f"{'─'*60}")
        print(f"Accuracy:  {model_data['accuracy']:.4f}")
        print(f"Precision: {model_data['precision']:.4f}")
        print(f"Recall:    {model_data['recall']:.4f}")
        print(f"F1-Score:  {model_data['f1']:.4f}")
        print(f"AUC Score: {model_data['auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, model_data['predictions'])
        print(f"  TN: {cm[0,0]}, FP: {cm[0,1]}")
        print(f"  FN: {cm[1,0]}, TP: {cm[1,1]}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, model_data['predictions'], 
                                   target_names=['No Disease', 'Disease']))

# ===================== VISUALIZATION =====================
def plot_confusion_matrices(results, y_test):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (model_name, model_data) in enumerate(results.items()):
        cm = confusion_matrix(y_test, model_data['predictions'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                   cbar=False, annot_kws={'size': 14, 'weight': 'bold'})
        axes[idx].set_title(f'{model_name}\nAccuracy: {model_data["accuracy"]:.4f}', 
                          fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=11)
        axes[idx].set_xlabel('Predicted Label', fontsize=11)
        axes[idx].set_xticklabels(['No Disease', 'Disease'])
        axes[idx].set_yticklabels(['No Disease', 'Disease'])
    
    plt.tight_layout()
    plt.savefig('03_confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrices plot saved as '03_confusion_matrices.png'")
    plt.close()

def plot_roc_curves(results, y_test):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 7))
    
    for model_name, model_data in results.items():
        y_pred_proba = model_data['predictions_proba']
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC: {model_data["auc"]:.4f})', 
                linewidth=2.5, marker='o', markersize=4, markevery=10)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1.5)
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('ROC Curve Comparison', fontsize=12, fontweight='bold')
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('04_roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curves plot saved as '04_roc_curves.png'")
    plt.close()

def plot_feature_importance(results, feature_names):
    """Plot feature importance for Random Forest model"""
    rf_model = results['Random Forest']['model']
    
    # Get feature importance
    importance = rf_model.feature_importances_
    indices = np.argsort(importance)[::-1][:10]  # Top 10 features
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    bars = plt.bar(range(len(indices)), importance[indices], color=colors)
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.ylabel('Importance Score', fontsize=11)
    plt.title('Top 10 Feature Importance (Random Forest)', fontsize=12, fontweight='bold')
    plt.ylim(0, max(importance[indices]) * 1.1)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('05_feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Feature importance plot saved as '05_feature_importance.png'")
    plt.close()

def plot_model_comparison(results):
    """Compare model metrics"""
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    model_names = list(results.keys())
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        values = [results[model][metric] for model in model_names]
        bars = axes[idx].bar(model_names, values, color=['#3498db', '#e74c3c'])
        axes[idx].set_title(f'{metric.upper()}', fontsize=11, fontweight='bold')
        axes[idx].set_ylim(0, 1.1)
        axes[idx].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.savefig('06_model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Model comparison plot saved as '06_model_comparison.png'")
    plt.close()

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
    
    result = "Disease Present ⚠️" if prediction == 1 else "No Disease ✓"
    
    return prediction, probability, result

# ===================== MAIN EXECUTION =====================
def main():
    print("\n" + "="*60)
    print("HEART DISEASE PREDICTION AI MODEL")
    print("="*60)
    
    # Load data
    df = load_data('heart.csv')
    
    # Explore data
    explore_data(df)
    
    # Preprocess data
    X, y = preprocess_data(df)
    
    # Analyze features
    analyze_features(X, y)
    
    # Split data into training and testing sets (80-20 split with stratification)
    print("\n" + "="*60)
    print("TRAIN-TEST SPLIT")
    print("="*60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n✓ Training set size: {X_train.shape[0]} samples")
    print(f"✓ Testing set size: {X_test.shape[0]} samples")
    print(f"✓ Train-Test ratio: 80-20")
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Train models
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Evaluate models
    evaluate_models(results, y_test)
    
    # Visualizations
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(results, X.columns)
    plot_model_comparison(results)
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE! ✓")
    print("="*60)
    
    # Determine best model
    best_model_name = max(results.items(), key=lambda x: x[1]['auc'])[0]
    best_model = results[best_model_name]['model']
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   AUC Score: {results[best_model_name]['auc']:.4f}")
    print(f"\n📊 All visualizations have been saved:")
    print(f"   - 01_target_distribution.png")
    print(f"   - 02_feature_correlation.png")
    print(f"   - 03_confusion_matrices.png")
    print(f"   - 04_roc_curves.png")
    print(f"   - 05_feature_importance.png")
    print(f"   - 06_model_comparison.png")
    
    # Example prediction
    print(f"\n{'─'*60}")
    print("EXAMPLE PREDICTION")
    print(f"{'─'*60}")
    
    # Create a sample patient data (using mean values from dataset)
    sample_patient = X_test.iloc[0].values
    pred, prob, result = predict_heart_disease(best_model, scaler, sample_patient)
    
    print(f"\nSample Patient Data:")
    for feature, value in zip(X.columns, sample_patient):
        print(f"  {feature:10s}: {value:.2f}")
    
    print(f"\nPrediction Result: {result}")
    print(f"Probability: {prob:.4f} ({prob*100:.2f}%)")
    
    print("\n" + "="*60 + "\n")
    
    return results, scaler, X.columns, best_model

if __name__ == "__main__":
    results, scaler, feature_names, best_model = main()
