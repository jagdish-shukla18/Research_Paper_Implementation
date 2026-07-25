# Architecture

This document describes the architectural structure of the project and how its components work together.

## 📁 Project Structure
```text
credit-risk-project/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── WORKFLOW.md
├── ARCHITECTURE.md
├── CONTRIBUTING.md
├── LICENSE
├── data/
├── models/
└── src/
    ├── preprocessing.py
    ├── training.py
    ├── prediction.py
    └── explanation.py
```

## 🧱 Application Architecture
The application is organized as a modular Streamlit project. The main app handles the user interface, while the supporting modules manage data loading, preprocessing, model training, prediction, and explainability.

```mermaid
graph TD
    A[Streamlit App] --> B[Data Loading]
    A --> C[Prediction Module]
    A --> D[Explanation Module]
    A --> E[Training Module]
    B --> F[Preprocessing Layer]
    C --> G[Model Artifacts]
    D --> G
    E --> G
    G --> A
```

## 🔄 Data Flow
Data flows from the source dataset through preprocessing into model training and then into dashboard presentation. The same flow supports both batch evaluation and single-case prediction.

```mermaid
flowchart LR
    Dataset --> Preprocessing
    Preprocessing --> Training
    Training --> Evaluation
    Evaluation --> Dashboard
```

## 🧠 Model Flow
The project trains three classifiers and compares their performance before selecting the best model for deployment.

```mermaid
graph TD
    A[Raw Features] --> B[Train/Test Split]
    B --> C[Logistic Regression]
    B --> D[Random Forest]
    B --> E[XGBoost]
    C --> F[Evaluation]
    D --> F
    E --> F
    F --> G[Best Model]
```

## 🎯 Prediction Flow
User inputs are transformed into a feature frame, passed to the saved model, and then converted into an interpretable risk category.

```mermaid
flowchart LR
    UserInput --> FeatureFrame
    FeatureFrame --> ModelPrediction
    ModelPrediction --> ProbabilityScore
    ProbabilityScore --> RiskCategory
    RiskCategory --> SHAPExplanation
```

## 🖥️ Dashboard Flow
The dashboard is organized into pages for data exploration, prediction, model performance, and explainability.

```mermaid
graph TD
    A[Home] --> B[Dataset Overview]
    A --> C[Prediction]
    A --> D[Model Performance]
    A --> E[Explainability]
```
