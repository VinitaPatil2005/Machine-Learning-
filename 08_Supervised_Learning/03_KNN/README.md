# K-Nearest Neighbors (KNN)

K-Nearest Neighbors (KNN) is a Supervised Machine Learning algorithm used for both Classification and Regression. It predicts the output based on the majority class (classification) or average value (regression) of the K nearest data points.

---

# Topics Covered

- Introduction to KNN
- Distance Metrics
- Model Implementation
- Model Evaluation
- Hyperparameter Tuning
- End-to-End Mini Project

---

# Folder Structure

```text
03_KNN/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Distance_Metrics.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Hyperparameters.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand KNN
- Understand Distance Metrics
- Choose the optimal K value
- Build KNN models
- Evaluate KNN models
- Tune Hyperparameters
- Build real-world classification projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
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

- What is KNN?
- Lazy Learning
- Instance-Based Learning
- Applications
- Advantages
- Disadvantages

---

## 2. Distance Metrics

- Euclidean Distance
- Manhattan Distance
- Minkowski Distance
- Hamming Distance
- Choosing K
- Curse of Dimensionality

---

## 3. Implementation

- Load Dataset
- Feature Scaling
- Train-Test Split
- Model Training
- Predictions
- Predict Probability
- Compare Different K Values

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

- n_neighbors
- weights
- algorithm
- metric
- p
- leaf_size

---

## 6. Mini Project

Breast Cancer Prediction using KNN

Includes

- Data Inspection
- Feature Scaling
- Model Training
- Evaluation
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
- Distance Visualization
- Best K Plot
- Confusion Matrix
- ROC Curve

---

# Skills Gained

- Distance-Based Learning
- Feature Scaling
- Hyperparameter Tuning
- Binary Classification
- Model Evaluation
- ROC Analysis

---

# Real-World Applications

- Disease Prediction
- Recommendation Systems
- Image Recognition
- Fraud Detection
- Customer Classification

---

# Best Practices

- Scale numerical features.
- Choose K using validation.
- Compare multiple distance metrics.
- Use odd K for binary classification.
- Evaluate using multiple metrics.

---

# Recommended Next Module

```text
04_Decision_Tree/
```

---

# Outcome

After completing this module, you will be able to build, evaluate, tune, and deploy KNN models for real-world classification problems.