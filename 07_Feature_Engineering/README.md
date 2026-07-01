# Feature Engineering

Feature Engineering is the process of creating, transforming, selecting, and extracting meaningful features from raw data to improve Machine Learning model performance.

---

# Topics Covered

- Introduction to Feature Engineering
- Feature Creation
- Feature Transformation
- Binning and Discretization
- Log and Power Transformations
- Date & Time Features
- Text Features
- Feature Selection
- Dimensionality Reduction
- End-to-End Mini Project

---

# Folder Structure

```text
07_Feature_Engineering/
│
├── README.md
├── Notes.md
│
├── 01_Introduction_to_Feature_Engineering.py
├── 02_Feature_Creation.py
├── 03_Feature_Transformation.py
├── 04_Binning_and_Discretization.py
├── 05_Log_and_Power_Transformation.py
├── 06_Date_Time_Features.py
├── 07_Text_Features.py
├── 08_Feature_Selection.py
├── 09_Dimensionality_Reduction_Basics.py
└── 10_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Create new features from existing data
- Transform numerical features
- Handle skewed distributions
- Create date and time features
- Extract text features
- Select important features
- Reduce dimensionality
- Build a complete Feature Engineering pipeline

---

# Libraries Used

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    PowerTransformer,
    LabelEncoder
)

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    chi2,
    mutual_info_classif,
    RFE
)

from sklearn.decomposition import PCA

from sklearn.tree import DecisionTreeClassifier

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

import nltk
```

---

# Feature Engineering Workflow

```text
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Feature Creation
      │
      ▼
Feature Transformation
      │
      ▼
Encoding
      │
      ▼
Scaling
      │
      ▼
Feature Selection
      │
      ▼
Dimensionality Reduction
      │
      ▼
Machine Learning
```

---

# 📖 Topics Explained

## 1. Introduction

- What is Feature Engineering?
- Importance
- Workflow
- Types

---

## 2. Feature Creation

- Family Size
- Is Alone
- Ratio Features
- Interaction Features
- Boolean Features
- Aggregation Features

---

## 3. Feature Transformation

- Standardization
- Normalization
- Mathematical Transformations
- Log Transformation
- Square Root Transformation

---

## 4. Binning and Discretization

- Equal Width Binning
- Equal Frequency Binning
- Manual Binning
- pd.cut()
- pd.qcut()

---

## 5. Log & Power Transformations

- Log
- Log1p
- Square Root
- Cube Root
- Box-Cox
- Yeo-Johnson

---

## 6. Date & Time Features

- Year
- Month
- Day
- Quarter
- Week
- Day Name
- Month Name
- Weekend Feature

---

## 7. Text Features

- Lowercase
- Tokenization
- Stopword Removal
- Stemming
- Lemmatization
- Bag of Words
- TF-IDF
- N-Grams

---

## 8. Feature Selection

- Filter Methods
- Wrapper Methods
- Embedded Methods
- Variance Threshold
- Chi-Square Test
- Mutual Information
- RFE
- Feature Importance

---

## 9. Dimensionality Reduction

- PCA
- Explained Variance
- Curse of Dimensionality
- LDA
- t-SNE

---

## 10. Mini Project

Complete Feature Engineering Pipeline using the Titanic Dataset.

---

# Visualizations Used

- Histogram
- Count Plot
- Box Plot
- Scatter Plot
- Bar Plot
- PCA Scatter Plot
- Explained Variance Plot

---

# Skills Gained

- Feature Creation
- Feature Transformation
- Feature Extraction
- Feature Selection
- Text Processing
- Date Feature Engineering
- Scaling
- Dimensionality Reduction
- Data Preparation

---

# Real-World Applications

Feature Engineering is used in

- Banking
- Healthcare
- Finance
- Marketing
- Retail
- Fraud Detection
- Recommendation Systems
- Natural Language Processing
- Computer Vision

---

# Best Practices

- Handle missing values before Feature Engineering.
- Use domain knowledge.
- Avoid data leakage.
- Scale data after feature creation.
- Perform feature selection before model training.
- Save preprocessing pipelines.
- Validate engineered features using model performance.

---

# Recommended Next Module

```text
08_Supervised_Learning/
```

Start with **Linear Regression** and learn supervised Machine Learning algorithms.

---

# Outcome

After completing this module, you will be able to convert raw datasets into high-quality Machine Learning-ready datasets using professional Feature Engineering techniques.