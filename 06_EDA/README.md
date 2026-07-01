# Exploratory Data Analysis (EDA)

Exploratory Data Analysis (EDA) is the process of understanding, exploring, and summarizing data before building Machine Learning models. It helps identify patterns, detect anomalies, discover relationships, and generate meaningful business insights.

---

# Topics Covered

- Introduction to EDA
- Univariate Analysis
- Bivariate Analysis
- Multivariate Analysis
- Correlation Analysis
- Outlier Analysis
- Feature Relationships
- Automated EDA Report
- End-to-End Mini Project

---

# Folder Structure

```text
06_EDA/
│
├── README.md
├── Notes.md
│
├── 01_Introduction_to_EDA.py
├── 02_Univariate_Analysis.py
├── 03_Bivariate_Analysis.py
├── 04_Multivariate_Analysis.py
├── 05_Correlation_Analysis.py
├── 06_Outlier_Analysis.py
├── 07_Feature_Relationships.py
├── 08_EDA_Report.py
└── 09_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand any dataset efficiently
- Explore numerical and categorical features
- Generate descriptive statistics
- Detect missing values and duplicates
- Analyze feature relationships
- Identify outliers
- Understand feature correlations
- Generate business insights
- Prepare data for Machine Learning

---

# Libraries Used

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import zscore

from statsmodels.stats.outliers_influence import variance_inflation_factor
```

---

# EDA Workflow

```text
Dataset
      │
      ▼
Data Inspection
      │
      ▼
Missing Value Analysis
      │
      ▼
Duplicate Check
      │
      ▼
Univariate Analysis
      │
      ▼
Bivariate Analysis
      │
      ▼
Multivariate Analysis
      │
      ▼
Correlation Analysis
      │
      ▼
Outlier Analysis
      │
      ▼
Feature Relationship Analysis
      │
      ▼
Business Insights
      │
      ▼
Machine Learning
```

---

# Topics Explained

## 1. Introduction to EDA

- Importance of EDA
- Types of EDA
- Objectives
- Workflow

---

## 2. Univariate Analysis

Analysis of a single feature

Examples

- Mean
- Median
- Mode
- Standard Deviation
- Variance
- Skewness
- Kurtosis

---

## 3. Bivariate Analysis

Relationship between two variables

Examples

- Correlation
- Covariance
- Crosstab
- GroupBy
- Pivot Table

---

## 4. Multivariate Analysis

Analysis involving multiple variables

Examples

- Multi-level GroupBy
- Multi-index Pivot Tables
- Aggregation
- Business Insights

---

## 5. Correlation Analysis

- Pearson Correlation
- Spearman Correlation
- Kendall Correlation
- Correlation Matrix
- Heatmap
- Multicollinearity
- VIF

---

## 6. Outlier Analysis

- IQR Method
- Z-Score Method
- Box Plot
- KDE Plot
- Histogram
- Scatter Plot
- Outlier Treatment

---

## 7. Feature Relationships

- Pair Plot
- Scatter Plot
- Violin Plot
- Box Plot
- Strip Plot
- Swarm Plot
- Feature Selection Basics

---

## 8. EDA Report

A complete automated EDA report including

- Statistics
- Visualizations
- Correlation
- Insights

---

## 9. Mini Project

Complete EDA on the Titanic Dataset including

- Data Cleaning
- Visualization
- Correlation Analysis
- Business Insights
- Final Conclusions

---

# Dataset Used

Titanic Dataset

Important Features

- Passenger Class
- Age
- Fare
- Gender
- Embarked
- Survival Status

---

# Visualizations Used

- Count Plot
- Histogram
- Box Plot
- Violin Plot
- KDE Plot
- Scatter Plot
- Pair Plot
- Heatmap
- Strip Plot
- Swarm Plot

---

# Skills Gained

- Data Exploration
- Statistical Analysis
- Data Visualization
- Correlation Analysis
- Outlier Detection
- Feature Relationship Analysis
- Business Insight Generation
- Data Understanding

---

# Real-World Applications

EDA is widely used in

- Finance
- Healthcare
- Marketing
- Retail
- Banking
- Insurance
- Manufacturing
- E-commerce

---

# Best Practices

- Always perform EDA before Feature Engineering.
- Combine statistics with visualizations.
- Investigate missing values before analysis.
- Validate insights with data.
- Never rely on a single visualization.
- Document important observations.
- Understand the dataset before building models.

---

# Recommended Next Module

```text
07_Feature_Engineering/
```

Learn how to create meaningful features that improve Machine Learning model performance.

---

# Outcome

After completing this module, you will be able to confidently explore any dataset, identify patterns, generate business insights, and prepare high-quality data for Machine Learning projects.