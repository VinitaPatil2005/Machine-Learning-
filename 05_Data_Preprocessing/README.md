# Data Preprocessing

Data Preprocessing is one of the most important phases of the Machine Learning workflow. Real-world datasets are often incomplete, inconsistent, and noisy. This module focuses on cleaning and transforming raw data into a format suitable for Machine Learning models.

---

## Topics Covered

- Introduction to Data Preprocessing
- Handling Missing Values
- Encoding Categorical Data
- Feature Scaling
- Handling Outliers
- Train-Test Split
- Imbalanced Data
- Preprocessing Pipeline
- End-to-End Mini Project

---

## Folder Structure

```text
05_Data_Preprocessing/
│
├── README.md
├── Notes.md
│
├── 01_Introduction_to_Data_Preprocessing.py
├── 02_Handling_Missing_Values.py
├── 03_Encoding_Categorical_Data.py
├── 04_Feature_Scaling.py
├── 05_Handling_Outliers.py
├── 06_Train_Test_Split.py
├── 07_Imbalanced_Data.py
├── 08_Preprocessing_Pipeline.py
└── 10_Mini_Project.py
```

---

# Learning Objectives

After completing this module, you will be able to

- Understand why preprocessing is essential
- Handle missing values professionally
- Encode categorical variables
- Scale numerical features
- Detect and handle outliers
- Split datasets correctly
- Handle imbalanced datasets
- Build reusable preprocessing pipelines
- Prepare datasets for Machine Learning models

---

# Libraries Used

```python
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    Normalizer
)

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.compose import ColumnTransformer

from imblearn.over_sampling import SMOTE
```

---

# Machine Learning Workflow

```text
Raw Dataset
      │
      ▼
Data Inspection
      │
      ▼
Data Cleaning
      │
      ▼
Missing Value Handling
      │
      ▼
Encoding
      │
      ▼
Feature Scaling
      │
      ▼
Outlier Handling
      │
      ▼
Train-Test Split
      │
      ▼
Pipeline
      │
      ▼
Machine Learning Model
```

---

# Skills Covered

- Data Cleaning
- Missing Value Imputation
- Feature Engineering Basics
- Data Transformation
- Data Encoding
- Feature Scaling
- Data Splitting
- Pipeline Creation
- Industry Best Practices

---

# Dataset Used

- Titanic Dataset

Dataset includes

- Passenger Information
- Age
- Fare
- Passenger Class
- Gender
- Embarked Port
- Survival Status

---

# Output

After completing this module, you will be able to create

- Clean Dataset
- Processed Dataset
- Encoded Dataset
- Scaled Dataset
- Ready-to-Train Machine Learning Dataset

---

# Best Practices

- Never train models on raw data.
- Perform Train-Test Split before fitting preprocessing objects.
- Fit preprocessing objects only on the training data.
- Transform the testing data using the fitted objects.
- Use Pipelines to automate preprocessing.
- Save preprocessing objects for deployment.

---

# Recommended Next Module

```
06_EDA/
```

Exploratory Data Analysis (EDA) will help understand patterns, relationships, distributions, and insights from the processed dataset before training Machine Learning models.

---

# Outcome

After completing this module, you will have a solid understanding of professional data preprocessing techniques used in real-world Machine Learning projects.