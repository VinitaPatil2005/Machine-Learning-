# Decision Tree

> Decision Tree is one of the most popular Supervised Machine Learning algorithms used for both Classification and Regression. It learns by recursively splitting the dataset into smaller subsets based on the best feature until a prediction can be made.

---

# Topics Covered

- Introduction
- Entropy
- Information Gain
- Gini Index
- Decision Tree Implementation
- Pruning
- Feature Importance
- End-to-End Mini Project

---

# Folder Structure

```text
04_Decision_Tree/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Entropy_Information_Gain.py
├── 03_Gini_Index.py
├── 04_Implementation.py
├── 05_Pruning_Feature_Importance.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Decision Trees
- Understand Entropy and Information Gain
- Understand Gini Index
- Build Decision Tree models
- Prevent Overfitting using Pruning
- Interpret Feature Importance
- Build real-world Decision Tree projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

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
Data Inspection
      │
      ▼
Train-Test Split
      │
      ▼
Decision Tree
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
Tree Visualization
      │
      ▼
Business Insights
```

---

# Topics Explained

## 1. Introduction

- Decision Tree
- Root Node
- Internal Node
- Leaf Node
- Splitting
- Branch
- Tree Depth

---

## 2. Entropy & Information Gain

- Entropy
- Pure Node
- Impure Node
- Information Gain
- Choosing Best Split

---

## 3. Gini Index

- Gini Formula
- CART Algorithm
- Gini vs Entropy

---

## 4. Implementation

- Load Dataset
- Build Decision Tree
- Prediction
- Tree Visualization
- Feature Importance

---

## 5. Pruning

- Overfitting
- Underfitting
- Pre-Pruning
- Post-Pruning
- Hyperparameters

---

## 6. Mini Project

Breast Cancer Prediction using Decision Tree

Includes

- Data Inspection
- Model Training
- Evaluation
- ROC Curve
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
- Entropy Curve
- Gini Curve
- Feature Importance
- Decision Tree
- Confusion Matrix
- ROC Curve

---

# Skills Gained

- Decision Tree Algorithms
- Feature Selection
- Model Interpretation
- Tree Visualization
- Feature Importance Analysis
- Tree Pruning

---

# Real-World Applications

- Disease Prediction
- Loan Approval
- Credit Risk Analysis
- Fraud Detection
- Customer Churn Prediction
- Employee Attrition

---

# Best Practices

- Prevent overfitting using pruning.
- Tune hyperparameters.
- Analyze Feature Importance.
- Compare Gini and Entropy.
- Evaluate using multiple metrics.

---

# Recommended Next Module

```text
05_Random_Forest/
```

---

# Outcome

After completing this module, you will understand how Decision Trees work internally, how they select the best split, and how to build interpretable machine learning models.