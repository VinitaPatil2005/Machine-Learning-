# Naive Bayes

> Naive Bayes is a fast and simple Supervised Machine Learning algorithm based on **Bayes' Theorem**. It is widely used for **Text Classification**, **Spam Detection**, **Sentiment Analysis**, and **Document Classification** because of its efficiency and high performance on high-dimensional data.

---

# Topics Covered

- Introduction
- Bayes Theorem
- Prior Probability
- Likelihood
- Posterior Probability
- Evidence
- Conditional Probability
- Feature Independence
- Gaussian Naive Bayes
- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Complement Naive Bayes
- Model Implementation
- Model Evaluation
- Hyperparameter Tuning
- Email Spam Detection Project

---

# Folder Structure

```text
07_Naive_Bayes/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Bayes_Theorem_Types.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Hyperparameters.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Bayes Theorem
- Calculate Prior and Posterior Probability
- Understand Conditional Probability
- Understand Feature Independence
- Differentiate all Naive Bayes Variants
- Build Naive Bayes Models
- Tune Hyperparameters
- Build NLP Projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import (
    GaussianNB,
    MultinomialNB,
    BernoulliNB,
    ComplementNB
)

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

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
Feature Extraction
      │
      ▼
Choose Naive Bayes Variant
      │
      ▼
Train Model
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

# 📖 Topics Explained

## 1. Introduction

- What is Naive Bayes?
- Why is it called Naive?
- Probability
- Supervised Learning
- Advantages
- Disadvantages
- Applications

---

## 2. Bayes Theorem & Types

- Bayes Theorem
- Prior Probability
- Likelihood
- Posterior Probability
- Evidence
- Conditional Probability
- GaussianNB
- MultinomialNB
- BernoulliNB
- ComplementNB

---

## 3. Implementation

- Load Dataset
- Train-Test Split
- GaussianNB
- MultinomialNB
- BernoulliNB
- Prediction
- Model Comparison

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

## 5. Hyperparameters

- var_smoothing
- alpha
- fit_prior
- class_prior
- binarize

---

## 6. Mini Project

Email Spam Detection using

- Text Cleaning
- TF-IDF
- Multinomial Naive Bayes
- Model Evaluation
- Business Insights

---

# Dataset Used

### Numerical Example

```python
from sklearn.datasets import load_breast_cancer
```

### NLP Project

SMS Spam Collection Dataset

---

# Visualizations

- Target Distribution
- Variant Comparison
- Accuracy Comparison
- Confusion Matrix
- ROC Curve

---

# Skills Gained

- Probability
- Bayes Theorem
- Text Classification
- NLP Basics
- TF-IDF
- Spam Detection
- Hyperparameter Tuning

---

# Real-World Applications

- Email Spam Detection
- Sentiment Analysis
- News Classification
- Fake News Detection
- Language Detection
- Medical Diagnosis
- Document Classification

---

# Best Practices

- Choose the correct Naive Bayes variant.
- Clean text before training.
- Use TF-IDF for NLP.
- Tune Alpha when needed.
- Compare Multiple Models.
- Evaluate using Multiple Metrics.

---

# Recommended Next Module

```text
09_Unsupervised_Learning/
    └── KMeans_Clustering/
```

---

# Outcome

After completing this module, you will understand Bayes Theorem, Probability, Conditional Probability, Naive Bayes Variants, Hyperparameter Tuning, and build real-world NLP applications such as Email Spam Detection.