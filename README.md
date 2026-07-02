# Heart Disease Prediction AI Model

A comprehensive machine learning project to predict heart disease using Python, Pandas, Scikit-learn, and advanced visualization techniques.

## 📊 Project Overview

This project implements multiple machine learning algorithms to predict the likelihood of heart disease in patients based on medical attributes. The model is trained and tested on the UCI Heart Disease Dataset.

## 🎯 Features

- **Data Analysis**: Comprehensive exploration of the heart disease dataset
- **Data Preprocessing**: Handling missing values, duplicates, and feature scaling
- **Machine Learning Models**:
  - Logistic Regression
  - Random Forest Classifier
- **Model Evaluation**: Multiple metrics including accuracy, precision, recall, F1-score, and AUC-ROC
- **Visualizations**: 6 detailed plots for insights
  1. Target distribution (Count & Percentage)
  2. Feature correlation analysis
  3. Confusion matrices comparison
  4. ROC curves comparison
  5. Feature importance (Top 10)
  6. Model metrics comparison

## 📋 Dataset

**File**: `heart.csv`

**Columns**:
- `age`: Age in years
- `sex`: Sex (1=male, 0=female)
- `cp`: Chest pain type (0-3)
- `trestbps`: Resting blood pressure (mm Hg)
- `chol`: Serum cholesterol (mg/dl)
- `fbs`: Fasting blood sugar > 120 mg/dl (1=true, 0=false)
- `restecg`: Resting electrocardiographic results (0-2)
- `thalach`: Maximum heart rate achieved
- `exang`: Exercise induced angina (1=yes, 0=no)
- `oldpeak`: ST depression induced by exercise
- `slope`: Slope of the ST segment (0-2)
- `ca`: Number of major vessels (0-4)
- `thal`: Thalassemia (0-3)
- `target`: Heart disease (1=yes, 0=no)

**Total Samples**: 303 patients

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Model

```bash
python heart_disease_prediction.py
```

## 📊 Expected Output

The script will generate:

1. **Console Output**:
   - Data loading summary
   - Statistical analysis
   - Model training metrics
   - Classification reports
   - Example prediction

2. **Visualization Files**:
   - `01_target_distribution.png` - Class distribution
   - `02_feature_correlation.png` - Feature importance for prediction
   - `03_confusion_matrices.png` - Prediction accuracy by class
   - `04_roc_curves.png` - Model performance comparison
   - `05_feature_importance.png` - Top 10 important features
   - `06_model_comparison.png` - All metrics side-by-side

## 📈 Model Performance

The model provides:
- **Accuracy**: Percentage of correct predictions
- **Precision**: Of predicted positive cases, how many are correct
- **Recall**: Of actual positive cases, how many are detected
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the Receiver Operating Characteristic curve

## 🔍 Data Preprocessing Steps

1. **Loading**: Read CSV file with Pandas
2. **Exploration**: Statistical summary and visualization
3. **Cleaning**: Handle missing values and duplicates
4. **Scaling**: Normalize features using StandardScaler
5. **Splitting**: 80% training, 20% testing with stratification

## 🤖 Machine Learning Models

### Logistic Regression
- Fast, interpretable linear model
- Good baseline for binary classification
- Provides probability scores

### Random Forest
- Ensemble method combining multiple decision trees
- Handles non-linear relationships
- Provides feature importance rankings

## 💡 Usage Example

```python
# Make predictions on new patient data
from heart_disease_prediction import predict_heart_disease

# Sample patient data (13 features)
sample_patient = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]

# Predict using the best model
prediction, probability, result = predict_heart_disease(
    best_model, 
    scaler, 
    sample_patient
)

print(f"Result: {result}")
print(f"Probability: {probability:.4f}")
```

## 📁 Project Structure

```
.
├── heart_disease_prediction.py  # Main model script
├── heart.csv                     # Dataset
├── README.md                     # This file
└── Generated Plots/
    ├── 01_target_distribution.png
    ├── 02_feature_correlation.png
    ├── 03_confusion_matrices.png
    ├── 04_roc_curves.png
    ├── 05_feature_importance.png
    └── 06_model_comparison.png
```

## 🔧 Customization

### Modify Train-Test Split
```python
test_size=0.2  # Change to 0.25 for 75-25 split
```

### Adjust Random Forest Parameters
```python
RF = RandomForestClassifier(
    n_estimators=100,    # Number of trees
    max_depth=10,        # Maximum tree depth
    random_state=42      # Reproducibility seed
)
```

## 📚 Key Libraries

- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning algorithms and metrics
- **Matplotlib & Seaborn**: Data visualization

## 🎓 Learning Outcomes

This project demonstrates:
- Data preprocessing and exploration techniques
- Binary classification problem solving
- Model training and evaluation
- Performance metrics interpretation
- Data visualization best practices
- Working with real-world medical datasets

## 📝 Notes

- The model is trained on historical data and should not be used as a medical diagnostic tool
- Always consult healthcare professionals for medical decisions
- The dataset contains 303 patient records from multiple sources

## 🤝 Contributing

Feel free to fork this project and make improvements!

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Created as an AI/ML educational project

---

**Last Updated**: July 2, 2026
