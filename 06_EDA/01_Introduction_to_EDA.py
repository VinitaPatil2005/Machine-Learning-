"""
===========================================================================
                INTRODUCTION TO EXPLORATORY DATA ANALYSIS (EDA)
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What is EDA?
- Why EDA?
- Objectives of EDA
- Types of EDA
- EDA Workflow
- Numerical and Categorical Features
- Real World Example

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("          EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

print()

print(df.head())

print()

"""
===========================================================================
                        WHAT IS EDA?
===========================================================================

Exploratory Data Analysis (EDA) is the process of
understanding, summarizing and analyzing a dataset
before building a Machine Learning model.

EDA helps us answer questions such as

- What does the dataset contain?
- Are there missing values?
- Which columns are numerical?
- Which columns are categorical?
- Are there outliers?
- Are features related?

EDA is the bridge between
Data Preprocessing and Machine Learning.
"""

"""
===========================================================================
                    WHY DO WE PERFORM EDA?
===========================================================================

EDA helps to

- Understand the dataset
- Find missing values
- Detect outliers
- Discover patterns
- Identify relationships
- Select useful features
- Improve model performance
"""

"""
===========================================================================
                    TYPES OF EDA
===========================================================================

1. Univariate Analysis

Analysis of a single feature.

Examples

- Age Distribution
- Fare Distribution

------------------------------------------------

2. Bivariate Analysis

Relationship between two features.

Examples

- Age vs Fare
- Sex vs Survival

------------------------------------------------

3. Multivariate Analysis

Relationship among multiple features.

Examples

- Pclass + Sex + Survival
"""

"""
===========================================================================
                    EDA WORKFLOW
===========================================================================

Dataset
↓
Inspect Dataset
↓
Understand Features
↓
Analyze Missing Values
↓
Study Individual Features
↓
Study Relationships
↓
Find Patterns
↓
Generate Insights
↓
Machine Learning
"""

"""
===========================================================================
                    NUMERICAL FEATURES
===========================================================================
"""

numerical_columns = df.select_dtypes(

    include=["int64", "float64"]

)

print("Numerical Features")

print(numerical_columns.columns)

print()

"""
===========================================================================
                    CATEGORICAL FEATURES
===========================================================================
"""

categorical_columns = df.select_dtypes(

    include=["object"]

)

print("Categorical Features")

print(categorical_columns.columns)

print()

"""
===========================================================================
                    DATASET OVERVIEW
===========================================================================
"""

print("Shape")

print(df.shape)

print()

print("Columns")

print(df.columns)

print()

print("Data Types")

print(df.dtypes)

print()

print("Missing Values")

print(df.isnull().sum())

print()

"""
===========================================================================
                    OBJECTIVES OF EDA
===========================================================================

- Understand the structure of the dataset.
- Detect data quality issues.
- Find patterns and trends.
- Discover relationships between variables.
- Generate useful business insights.
- Prepare data for Machine Learning.

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Hospital Dataset
↓
Patient Information
↓
Find Missing Values
↓
Analyze Age Distribution
↓
Relationship between Age and Disease
↓
Generate Medical Insights
↓
Build Disease Prediction Model

===========================================================================
                            ERRORS
===========================================================================

1. Do not build a model without understanding the dataset.
2. Do not ignore missing values.
3. Do not ignore duplicate records.
4. Do not ignore outliers.
5. EDA should always be performed before Feature Engineering.

===========================================================================
                        MEMORY TIPS
===========================================================================

EDA
↓
Understand Data

----------------------------
Univariate
↓
One Feature

----------------------------
Bivariate
↓
Two Features

---------------------------
Multivariate
↓
Multiple Features

----------------------------
Goal
↓
Generate Insights

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is EDA?
2. Why is EDA important?
3. What are the types of EDA?
4. What is Univariate Analysis?
5. What is Bivariate Analysis?
6. What is Multivariate Analysis?
7. Why is EDA performed before Machine Learning?
8. What are numerical features?
9. What are categorical features?
10. What are the objectives of EDA?

===========================================================================
"""