<<<<<<< HEAD
# Projeto_Iacd – Machine Learning Pipeline

## Overview

This project implements a complete Data Science pipeline to predict the survival of patients diagnosed with **Hepatocellular Carcinoma (HCC)** after 1 year.

The HCC dataset was collected at the **Coimbra Hospital and University Center (CHUC) in Portugal** and contains real clinical data of patients diagnosed with HCC. 

The goal is to classify patients into:
- **Lives**
- **Dies**

The project covers all major stages of a Machine Learning workflow, including data preprocessing, model training, evaluation, and comparison.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## Dataset

The dataset used is the **HCC (Hepatocellular Carcinoma) dataset**, containing real clinical data from patients.

Target variable:
- `Class` → Survival outcome (Lives / Dies)

---

## Data Preprocessing

### Feature Selection
- Removed irrelevant columns:
  - `Encephalopathy`
  - `Ascites`

### Data Separation
- Features → `X`
- Target → `y`

### Handling Missing Values
- Numerical features → Mean imputation
- Categorical features → Most frequent value

### Data Transformation
- Numerical → StandardScaler (normalization)
- Categorical → OneHotEncoder

### Pipeline
Used `ColumnTransformer` + `Pipeline` to:
- Automate preprocessing
- Avoid data leakage
- Ensure reproducibility

---

## Models Implemented

### Decision Tree Classifier
- Handles non-linear relationships
- Configured with:
  - `class_weight="balanced"`
  - `random_state=42`

### K-Nearest Neighbors (KNN)
- Distance-based algorithm
- Sensitive to scaling (handled in preprocessing)

---

## Cross-Validation

Used **5-Fold Cross Validation** to evaluate model robustness.

### Results

| Model         | CV Scores                                      | Mean Score |
|--------------|-----------------------------------------------|-----------|
| Decision Tree | [0.739, 0.652, 0.609, 0.478, 0.652]           | 0.626     |
| KNN           | [0.696, 0.739, 0.783, 0.652, 0.696]           | 0.713     |

	KNN shows better generalization performance.

---

###### Model Evaluation

### Metrics Used

- Accuracy
- Precision
- Recall
- F1-score
- ROC AUC
- Confusion Matrix

---

## Decision Tree Results

- Accuracy: **0.64**
- ROC AUC: **0.64**

### Insights
- Balanced performance between classes
- Lower ability to discriminate compared to KNN
- May suffer from overfitting

---

## KNN Results

- Accuracy: **0.72**
- ROC AUC: **0.73**

### Insights
- Best overall performance
- High recall for "Lives" class (0.93)
- Better generalization capability

---

## Confusion Matrix

Used to analyze:
- True Positives (TP)
- True Negatives (TN)
- False Positives (FP)
- False Negatives (FN)

Provides insight into:
- Types of errors
- Model bias toward classes

---

## Visualizations

The project includes:
- Confusion matrices with detailed labels
- Cross-validation score comparison
- Performance metrics visualization

---

## Conclusions

- Data preprocessing significantly improved model performance
- KNN outperformed Decision Tree in:
  - Accuracy
  - ROC AUC
  - Generalization
- Cross-validation ensured reliable evaluation
- Pipelines helped maintain clean and reproducible code
=======
# Projeto_Iacd
>>>>>>> f9fe0e3ea7a2e85e36bc2a9be147ffbaa7b69e72
