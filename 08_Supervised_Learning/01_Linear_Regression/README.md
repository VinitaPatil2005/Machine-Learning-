# Linear Regression

Linear Regression is one of the most fundamental Supervised Machine Learning algorithms. It is used to predict continuous numerical values by finding the best-fit linear relationship between independent variables and the target variable.

---

# Topics Covered

- Introduction to Linear Regression
- Assumptions of Linear Regression
- Model Implementation
- Model Evaluation
- Regularization
- End-to-End Mini Project

---

# Folder Structure

```text
01_Linear_Regression/
│
├── README.md
├── Notes.md
│
├── 01_Introduction.py
├── 02_Assumptions.py
├── 03_Implementation.py
├── 04_Model_Evaluation.py
├── 05_Regularization.py
└── 06_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand Linear Regression
- Differentiate Regression and Classification
- Implement Linear Regression using Scikit-learn
- Interpret model coefficients
- Evaluate regression models
- Understand overfitting and regularization
- Build real-world regression projects

---

# Libraries Used

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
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
Feature Engineering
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

- Machine Learning
- Supervised Learning
- Linear Regression
- Types
- Regression vs Classification
- Applications

---

## 2. Assumptions

- Linearity
- Independence
- Homoscedasticity
- Normality
- No Multicollinearity

---

## 3. Implementation

- Load Dataset
- Train-Test Split
- Train Model
- Prediction
- Coefficient
- Intercept
- Regression Equation

---

## 4. Model Evaluation

Metrics

- MAE
- MSE
- RMSE
- R² Score
- Adjusted R²

Plots

- Actual vs Predicted
- Residual Plot
- Error Distribution

---

## 5. Regularization

- Overfitting
- Underfitting
- Bias-Variance Tradeoff
- Ridge Regression
- Lasso Regression
- ElasticNet

---

## 6. Mini Project

Salary Prediction using Linear Regression

Includes

- Data Cleaning
- Visualization
- Training
- Evaluation
- Business Insights

---

# Dataset Used

Salary Dataset

Features

- YearsExperience

Target

- Salary

---

# Visualizations

- Scatter Plot
- Regression Line
- Residual Plot
- Histogram
- Actual vs Predicted Plot
- R² Comparison
- RMSE Comparison

---

# Skills Gained

- Regression Modeling
- Data Splitting
- Prediction
- Model Evaluation
- Residual Analysis
- Regularization
- Business Insight Generation

---

# Real-World Applications

- Salary Prediction
- House Price Prediction
- Stock Price Forecasting
- Sales Forecasting
- Insurance Cost Prediction
- Demand Forecasting

---

# Best Practices

- Perform EDA before training.
- Validate assumptions.
- Evaluate on unseen data.
- Compare multiple metrics.
- Use Regularization when necessary.
- Avoid extrapolation.

---

# Recommended Next Module

```text
02_Logistic_Regression/
```

---

# Outcome

After completing this module, you will be able to build, evaluate, interpret, and improve Linear Regression models for real-world prediction problems.