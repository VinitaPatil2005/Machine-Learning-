# Random Forest

> Random Forest is an Ensemble Learning algorithm that combines multiple Decision Trees using **Bagging (Bootstrap Aggregating)** and **Random Feature Selection** to produce more accurate and robust predictions. It is widely used for both Classification and Regression problems.

---

# Topics Covered

- Introduction to Random Forest
- Bagging
- Bootstrap Sampling
- Out-of-Bag (OOB) Score
- Random Feature Selection
- Model Implementation
- Model Evaluation
- Hyperparameter Tuning
- Feature Importance
- End-to-End Mini Project

---

# Folder Structure

```text
05_Random_Forest/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Bagging_Bootstrap_OOB.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Hyperparameters_Feature_Importance.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Ensemble Learning
- Understand Bagging
- Understand Bootstrap Sampling
- Understand OOB Score
- Build Random Forest Models
- Interpret Feature Importance
- Tune Hyperparameters
- Build Real-World ML Projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
```

---

# Machine Learning Workflow

```text
Dataset
      │
      ▼
Bootstrap Sampling
      │
      ▼
Multiple Decision Trees
      │
      ▼
Majority Voting
      │
      ▼
Prediction
      │
      ▼
Model Evaluation
      │
      ▼
Feature Importance
      │
      ▼
Business Insights
```

---

# 📖 Topics Explained

## 1. Introduction

- Ensemble Learning
- Multiple Decision Trees
- Majority Voting
- Averaging
- Applications

---

## 2. Bagging & Bootstrap Sampling

- Bootstrap Sampling
- Sampling with Replacement
- Bagging
- OOB Samples
- OOB Score

---

## 3. Implementation

- Load Dataset
- Train-Test Split
- RandomForestClassifier
- Prediction
- Probability Prediction
- Feature Importance

---

## 4. Model Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- ROC Curve

---

## 5. Hyperparameter Tuning

- n_estimators
- criterion
- max_depth
- max_features
- bootstrap
- oob_score
- Feature Importance

---

## 6. Mini Project

Breast Cancer Prediction using Random Forest

Includes

- Data Inspection
- Model Training
- Evaluation
- OOB Score
- Feature Importance
- Business Insights

---

# Dataset Used

Breast Cancer Dataset

```python
from sklearn.datasets import load_breast_cancer
```

---

# Visualizations

- Target Distribution
- Workflow Diagram
- Accuracy vs Number of Trees
- Feature Importance
- Confusion Matrix
- ROC Curve

---

# Skills Gained

- Ensemble Learning
- Bagging
- Bootstrap Sampling
- OOB Validation
- Feature Importance
- Hyperparameter Tuning

---

# Real-World Applications

- Disease Prediction
- Credit Risk Analysis
- Fraud Detection
- Customer Churn
- Stock Market Prediction
- Recommendation Systems

---

# Best Practices

- Use enough trees (`n_estimators >= 100`).
- Enable OOB Score whenever possible.
- Tune `max_depth`.
- Tune `max_features`.
- Analyze Feature Importance.
- Evaluate using multiple metrics.

---

# Recommended Next Module

```text
06_SVM/
```

---

# Outcome

After completing this module, you will understand the internal working of Random Forest, Bootstrap Sampling, Bagging, OOB Score, Feature Importance, and Hyperparameter Tuning, enabling you to build highly accurate machine learning models.