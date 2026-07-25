# Workflow

This document describes the complete lifecycle of the credit risk project, from dataset intake to interactive explainability in the dashboard.

## 🔄 End-to-End Pipeline
```mermaid
graph TD
    A[Dataset] --> B[Preprocessing]
    B --> C[Feature Preparation]
    C --> D[Train/Test Split]
    D --> E[Logistic Regression]
    D --> F[Random Forest]
    D --> G[XGBoost]
    E --> H[Model Evaluation]
    F --> H
    G --> H
    H --> I[Best Model Selection]
    I --> J[Prediction]
    J --> K[SHAP Explainability]
    K --> L[Streamlit Dashboard]
```

## 1. Dataset Intake
The workflow starts with the German Credit Risk dataset. If the data file is missing, the project creates a fallback sample so the app remains functional and demo-ready.

## 2. Preprocessing
The preprocessing stage prepares the raw input values for machine learning. Numeric columns and categorical columns are handled consistently so the model can consume them properly.

## 3. Feature Preparation
The project uses the curated feature set as model-ready input. This keeps the pipeline straightforward while preserving explainability.

## 4. Train-Test Split
The data is divided into training and test sets to evaluate the models fairly and to reduce overfitting risk.

## 5. Model Training
Three classifiers are trained:
- Logistic Regression
- Random Forest
- XGBoost

## 6. Model Evaluation
Each trained model is assessed with standard metrics including accuracy, precision, recall, F1 score, and ROC-AUC.

## 7. Best Model Selection
The best-performing model is selected based on evaluation results and saved for later use.

## 8. Prediction
The saved model predicts the probability of a customer being a bad credit risk. That probability is converted into a simple business risk category.

## 9. Explainability
SHAP values are computed to show which features most strongly influenced each prediction. These explanations are then presented in a readable form.

## 10. Dashboard Delivery
The final results are surfaced in a Streamlit dashboard so users can explore the dataset, review model performance, and understand predictions.
