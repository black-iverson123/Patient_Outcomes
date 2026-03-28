# 🧪 HIV/AIDS Event Prediction — Model Optimization & MLOps

## 📌 Overview
This project focuses on predicting whether a patient will experience a clinical event using structured healthcare data. It demonstrates a complete machine learning workflow, from feature engineering and model selection to evaluation and experiment tracking.

---

## 🎯 Objectives
- Build reliable classification models for healthcare prediction
- Compare linear and ensemble models
- Optimize performance using GridSearchCV
- Apply proper evaluation metrics (ROC AUC, Recall, F1)
- Introduce MLOps practices using MLflow

---

## 🧠 Problem Framing
- **Task:** Binary Classification (Event vs No Event)
- **Domain Challenge:**
  - High recall is critical (avoid missing high-risk patients)
  - Precision must be controlled to reduce false alarms

---

## ⚙️ Tech Stack
- Python
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn
- MLflow (experiment tracking)
- Click(command line control)

---

## 📊 Workflow
```text
Data → Feature Selection(Kbest) → Feature Engineering(polynomial transformations) → Model Training → Hyperparameter Tuning → Evaluation → Tracking
```

---

## 🔍 Feature Engineering
- Selected top features using statistical methods (e.g., SelectKBest)
- Applied polynomial feature transformation
- Explored interaction-only vs full polynomial expansion

---

## 🤖 Models Used

### 1. Logistic Regression
- Interpretable baseline model
- Supports regularization (L1, ElasticNet)

### 2. Random Forest
- Captures non-linear relationships
- Robust to feature interactions and noise

---

## 🔧 Hyperparameter Tuning
- Used `GridSearchCV`
- Optimized using **ROC AUC** as primary metric

---

## 📈 Evaluation Metrics
- **ROC AUC** → Overall model discrimination
- **Recall** → Critical for healthcare (detecting true positives)
- **Precision** → Controls false positives
- **F1 Score** → Balance between precision and recall

---

## 📉 Threshold Tuning
Instead of using the default 0.5 threshold:
- Custom thresholds were applied per model
- Improved recall-performance tradeoff

---

## 🔄 Experiment Tracking (MLflow)
- Logged:
  - Model parameters
  - Metrics
  - Trained models
- Structured runs per model for clean comparison

---

## 📊 Results Summary
- Logistic Regression provided strong baseline performance
- Random Forest captured additional non-linear patterns
- Both models achieved competitive ROC AUC scores
- Threshold tuning improved recall for clinical relevance

---

## ✅ Key Takeaways
- Demonstrates end-to-end ML workflow
- Shows understanding of healthcare-specific evaluation
- Applies structured experimentation
- Introduces MLOps practices

---

## Updates
 - The project now implements a modular pipeline for data preprocessing, feature selection and model training with logistic and forest classifiers

## 👤 Author

Black-iverson123

---

