# Explainable AI Credit Risk Dashboard

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b?logo=streamlit) ![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-4b8bbe) ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-f7931e) ![GitHub](https://img.shields.io/badge/GitHub-Open%20Source-181717?logo=github)

A polished, explainable machine learning project for credit risk assessment built with Python and Streamlit. This project demonstrates how predictive modeling and explainable AI can be combined into a practical financial decision-support dashboard.

## 🌟 Why This Project Matters
Credit decisions require both strong predictive performance and understandable reasoning. This project provides a transparent view into model predictions using SHAP, helping analysts and stakeholders interpret why a customer may be flagged as high, medium, or low risk.

## ✨ Features
- Interactive Streamlit dashboard
- Dataset exploration and visualization
- Customer-level risk prediction workflow
- Model comparison across multiple classifiers
- ROC-AUC, precision-recall, and confusion matrix visualizations
- SHAP-based feature contribution analysis
- Business-friendly interpretation and action recommendations
- Exportable prediction and contribution tables

## 🧭 Dashboard Pages
- Home
- Dataset Overview
- Predict Customer Risk
- Model Performance
- Explainability

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- SHAP
- Matplotlib
- Plotly
- Streamlit

## 📊 Dataset
The project uses the German Credit Risk dataset. When the dataset file is not present, the application creates a structured fallback sample so the workflow remains runnable.

## 🧠 Machine Learning Workflow
1. Load the dataset
2. Preprocess and prepare features
3. Split data into training and testing sets
4. Train Logistic Regression, Random Forest, and XGBoost models
5. Compare model performance using standard classification metrics
6. Select the best-performing model
7. Generate SHAP explanations for predictions
8. Present results in a Streamlit dashboard

## 📈 Model Comparison
The dashboard evaluates and compares models using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## 🔍 Explainable AI
SHAP values are used to highlight the features that most strongly influence the model’s prediction. The dashboard presents this information in a business-friendly way so it can be understood by both technical and non-technical audiences.

## 🚀 Installation
```bash
pip install -r requirements.txt
```

## ▶️ Run the App
```bash
streamlit run app.py
```

## 🧪 Project Structure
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

## 📸 Screenshots
Placeholder visuals for portfolio use:
- Home
![alt text](Images/Home.png)
- Dataset
![alt text](Images/Dataset.png)
- Prediction
![alt text](Images/Prediction.png)
- Performance
![alt text](Images/Performance.png)
- Explainability
![alt text](Images/Explainability.png)

## 🏆 Results

|        Model        | Accuracy |  ROC-AUC  |
|---------------------|----------|-----------|
| Logistic Regression | 0.86     | 0.938     |
| Random Forest       | 0.88     | **0.955** |
| XGBoost             | **0.91** | 0.944     |

Random Forest achieved the highest ROC-AUC and was selected as the final deployment model.

## 🧩 Future Improvements
- Add deployment support with a cloud-hosted API
- Improve model tuning and evaluation depth
- Expand fairness and bias monitoring
- Add richer user authentication and role-based views

## 👤 Author
Jagdish Shukla
B.Tech Computer Engineering
NMIMS Navi Mumbai
GitHub:
https://github.com/jagdish-shukla18

LinkedIn:
https://www.linkedin.com/in/jagdishshukla/

## 🤝 Contributing
Contributions are welcome. Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.
