# Heart Disease Detection — Deep Learning & ML Comparison

A deep learning project for heart disease classification using a 1D CNN model trained on the UCI Heart Disease dataset. Includes a full comparison against 6 classical machine learning algorithms.

## What This Project Does

### CNN Model (`cnn.py`)
Builds and trains a **1D Convolutional Neural Network** on tabular medical data:
- Conv1D → BatchNormalization → MaxPooling1D → Dropout → Dense
- Callbacks: EarlyStopping, ReduceLROnPlateau
- Evaluated against Random Forest, SVM, and KNN baselines

### Model Comparison (`karsilastima.py`)
Benchmarks **7 algorithms** on the same dataset:

| Model | Type |
|-------|------|
| CNN (1D Conv) | Deep Learning |
| Random Forest | Ensemble |
| SVM | Kernel Method |
| K-Nearest Neighbors | Instance-Based |
| Decision Tree | Tree-Based |
| Logistic Regression | Linear |
| Linear Discriminant Analysis | Dimensionality Reduction |

Evaluation: Accuracy, ROC-AUC, Confusion Matrix, Cross-Validation, Feature Importance

### Demo (`demo.py`)
Interactive prediction demo using the saved trained model.

## Dataset

[UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease) — Cleveland subset (303 patients, 14 features). Downloaded directly from UCI repository at runtime.

**Features:** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression, slope, number of vessels, thalassemia

**Target:** Binary (0 = No disease, 1 = Disease)

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=Keras&logoColor=white)

## Installation

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

## Usage

```bash
# Train CNN and baseline models
python cnn.py

# Run full model comparison (7 algorithms)
python karsilastima.py

# Run demo with saved model
python demo.py
```

## Saved Model

Pre-trained model artifacts in `models/`:
- `heart_disease_model.h5` — Trained Keras CNN model
- `heart_disease_model_scaler.pkl` — Fitted StandardScaler for preprocessing
- `heart_disease_model_results.pkl` — Evaluation results

## Output Visualizations

| File | Description |
|------|-------------|
| `cnn_egitim_sureci.png` | Training/validation loss and accuracy curves |
| `cnn_confusion_matrix.png` | CNN confusion matrix |
| `karisiklik_matrisleri.png` | All models confusion matrices |
| `roc_karsilastirma.png` | ROC curve comparison (all 7 models) |
| `model_dogruluk_karsilastirmasi.png` | Accuracy bar chart |
| `ozellik_onemliligi.png` | Feature importance (Random Forest) |
| `korelasyon_matrisi.png` | Feature correlation heatmap |
| `sinif_dagilimi.png` | Class distribution |
