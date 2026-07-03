# Logistic Regression

Logistic Regression is one of the most widely used Supervised Machine Learning algorithms for **classification** problems. It predicts the probability of an observation belonging to a particular class and converts that probability into a class label.

---

# Topics Covered

- Introduction to Logistic Regression
- Sigmoid Function
- Model Implementation
- Model Evaluation
- Hyperparameters
- End-to-End Mini Project

---

# Folder Structure

```text
02_Logistic_Regression/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Sigmoid_Function.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Hyperparameters.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Classification problems
- Understand Logistic Regression
- Understand the Sigmoid Function
- Build classification models
- Predict probabilities
- Evaluate classification models
- Tune Logistic Regression hyperparameters
- Build real-world classification projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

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
Data Cleaning
      │
      ▼
EDA
      │
      ▼
Feature Scaling
      │
      ▼
Train-Test Split
      │
      ▼
Model Training
      │
      ▼
Prediction
      │
      ▼
Model Evaluation
      │
      ▼
Business Insights
```

---

# Topics Explained

## 1. Introduction

- Classification
- Logistic Regression
- Types
- Regression vs Classification
- Applications

---

## 2. Sigmoid Function

- Sigmoid Equation
- Probability
- Decision Boundary
- Odds
- Log Odds

---

## 3. Implementation

- Load Dataset
- Feature Scaling
- Train-Test Split
- Model Training
- Prediction
- Probability Prediction

---

## 4. Model Evaluation

Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

Plots

- Confusion Matrix
- ROC Curve

---

## 5. Hyperparameters

- penalty
- C
- solver
- max_iter
- class_weight

---

## 6. Mini Project

Breast Cancer Prediction

Includes

- Data Inspection
- Scaling
- Model Training
- Evaluation
- Business Insights

---

# Dataset Used

Breast Cancer Dataset

Source

```python
from sklearn.datasets import load_breast_cancer
```

---

# Visualizations

- Target Distribution
- Sigmoid Curve
- Confusion Matrix
- ROC Curve

---

# Skills Gained

- Binary Classification
- Probability Prediction
- Feature Scaling
- Model Evaluation
- Hyperparameter Tuning
- ROC Analysis

---

# Real-World Applications

- Disease Prediction
- Spam Detection
- Customer Churn
- Fraud Detection
- Credit Risk
- Loan Approval

---

# Best Practices

- Scale numerical features.
- Use stratified train-test split.
- Evaluate using multiple metrics.
- Tune hyperparameters.
- Use ROC AUC for binary classification.

---

# Recommended Next Module

```text
03_KNN/
```

---

# Outcome

After completing this module, you will be able to build, evaluate, interpret, and improve Logistic Regression models for real-world classification problems.