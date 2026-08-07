# Support Vector Machine (SVM)

> Support Vector Machine (SVM) is a powerful Supervised Machine Learning algorithm used for both Classification and Regression. It finds the optimal decision boundary (Hyperplane) that maximizes the margin between different classes, making it one of the most effective algorithms for classification problems.

---

# Topics Covered

- Introduction
- Hyperplane
- Support Vectors
- Margin
- Hard Margin
- Soft Margin
- Kernel Trick
- Linear Kernel
- Polynomial Kernel
- RBF Kernel
- Sigmoid Kernel
- Model Implementation
- Model Evaluation
- Hyperparameter Tuning
- End-to-End Mini Project

---

# Folder Structure

```text
06_SVM/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Hyperplane_Kernels.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Hyperparameters.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Support Vector Machines
- Understand Hyperplanes
- Understand Support Vectors
- Understand Maximum Margin
- Understand Kernel Trick
- Choose the appropriate Kernel
- Build SVM Models
- Tune Hyperparameters
- Build Real-World Classification Projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC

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
Data Inspection
      │
      ▼
Train-Test Split
      │
      ▼
Feature Scaling
      │
      ▼
SVM Model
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

- What is SVM?
- Classification
- Regression
- Advantages
- Disadvantages
- Applications

---

## 2. Hyperplane & Kernels

- Hyperplane
- Decision Boundary
- Support Vectors
- Margin
- Hard Margin
- Soft Margin
- Kernel Trick
- Linear Kernel
- Polynomial Kernel
- RBF Kernel
- Sigmoid Kernel

---

## 3. Implementation

- Load Dataset
- Train-Test Split
- Feature Scaling
- Train Model
- Predictions
- Compare Different Kernels

---

## 4. Model Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- Classification Report
- ROC Curve

---

## 5. Hyperparameter Tuning

- C
- Kernel
- Gamma
- Degree
- coef0
- Probability
- Shrinking
- Decision Function Shape

---

## 6. Mini Project

Breast Cancer Prediction using Support Vector Machine

Includes

- Data Inspection
- Feature Scaling
- Model Training
- Evaluation
- ROC Curve
- Confusion Matrix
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
- Kernel Comparison
- ROC Curve
- Confusion Matrix
- Accuracy Comparison

---

# Skills Gained

- Binary Classification
- Feature Scaling
- Kernel Selection
- Model Evaluation
- Hyperparameter Tuning
- Performance Analysis

---

# Real-World Applications

- Cancer Detection
- Face Recognition
- Handwriting Recognition
- Fraud Detection
- Text Classification
- Spam Detection
- Bioinformatics
- Sentiment Analysis

---

# Best Practices

- Always Scale Features.
- Start with the RBF Kernel.
- Tune C and Gamma.
- Compare Multiple Kernels.
- Evaluate using Multiple Metrics.
- Use Cross Validation.

---

# Recommended Next Module

```text
07_Naive_Bayes/
```

---

# Outcome

After completing this module, you will understand how Support Vector Machines work, how to choose the right Kernel, tune important hyperparameters, and build highly accurate classification models for real-world problems.