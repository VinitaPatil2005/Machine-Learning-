"""
===========================================================================
                    HANDLING MISSING VALUES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("                 HANDLING MISSING VALUES")
print("="*80)

print()

print(df.head())

print()

"""
===========================================================================
                    WHAT ARE MISSING VALUES?
===========================================================================

Missing values are data points that are not available.

Common representations

- NaN
- None
- Null

Example

Age

22
35
NaN
18

Machine Learning algorithms generally cannot
work efficiently with missing values.

Therefore,

missing values should be handled before
training the model.
"""

"""
===========================================================================
                    CHECK MISSING VALUES
===========================================================================
"""

print("="*80)
print("MISSING VALUES")
print("="*80)

print(df.isnull().sum())

print()

print("Total Missing Values")

print(df.isnull().sum().sum())

print()

"""
===========================================================================
                    IDENTIFY NUMERICAL COLUMNS
===========================================================================
"""

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

print("Numerical Columns")

print(numerical_columns)

print()

"""
===========================================================================
                    IDENTIFY CATEGORICAL COLUMNS
===========================================================================
"""

categorical_columns = df.select_dtypes(
    include=["object"]
).columns

print("Categorical Columns")

print(categorical_columns)

print()

"""
===========================================================================
                    MEAN IMPUTATION
===========================================================================

Used for

- Numerical Columns

Works well when data is normally distributed.
"""

mean_imputer = SimpleImputer(
    strategy="mean"
)

df["Age_Mean"] = mean_imputer.fit_transform(
    df[["Age"]]
)

print(df[["Age", "Age_Mean"]].head(10))

print()

"""
===========================================================================
                    MEDIAN IMPUTATION
===========================================================================

Used when

- Outliers are present.

Median is generally preferred over Mean
for skewed data.
"""

median_imputer = SimpleImputer(
    strategy="median"
)

df["Age_Median"] = median_imputer.fit_transform(
    df[["Age"]]
)

print(df[["Age", "Age_Median"]].head(10))

print()

"""
===========================================================================
                    MOST FREQUENT IMPUTATION
===========================================================================

Used for

- Categorical Columns

Example

Embarked

C
S
S
NaN

↓

Replace with

S
"""

mode_imputer = SimpleImputer(
    strategy="most_frequent"
)

df["Embarked_New"] = mode_imputer.fit_transform(
    df[["Embarked"]]
).ravel()

print(df[["Embarked", "Embarked_New"]].head(10))

print()

"""
===========================================================================
                    CONSTANT IMPUTATION
===========================================================================

Replace missing values with
a constant value.
"""

constant_imputer = SimpleImputer(

    strategy="constant",

    fill_value="Unknown"

)

df["Cabin_New"] = constant_imputer.fit_transform(
    df[["Cabin"]]
).ravel()

print(df[["Cabin", "Cabin_New"]].head())

print()

"""
===========================================================================
                    BEFORE AND AFTER
===========================================================================
"""

print("Missing Values Before")

print(df[["Age"]].isnull().sum())

print()

print("Missing Values After Mean Imputation")

print(df["Age_Mean"].isnull().sum())

print()

"""
===========================================================================
                    COMPLETE DATASET IMPUTATION
===========================================================================

Fill all numerical columns.
"""

num_imputer = SimpleImputer(
    strategy="median"
)

df[numerical_columns] = num_imputer.fit_transform(
    df[numerical_columns]
)

print("Numerical Missing Values")

print(df[numerical_columns].isnull().sum())

print()

"""
===========================================================================
                    CATEGORICAL IMPUTATION
===========================================================================
"""

cat_imputer = SimpleImputer(
    strategy="most_frequent"
)

df[categorical_columns] = cat_imputer.fit_transform(
    df[categorical_columns]
)

print("Categorical Missing Values")

print(df[categorical_columns].isnull().sum())

print()

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Hospital Dataset

Age
↓

Median

Gender
↓

Most Frequent

City
↓

Most Frequent

Income
↓

Mean

After preprocessing

↓

Train Machine Learning Model

===========================================================================
                            ERRORS
===========================================================================

1. Do not remove an entire column unless it contains too many missing values.
2. Do not use Mean for categorical columns.
3. Median is usually better than Mean when outliers are present.
4. Always fit the imputer on the training data only to avoid data leakage.
5. Check missing values again after imputation.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What are missing values?
2. Why do missing values affect machine learning?
3. What is SimpleImputer?
4. Difference between Mean and Median imputation?
5. Why is Median preferred when outliers exist?
6. Which strategy is used for categorical columns?
7. What is Constant Imputation?
8. Why should imputation be performed after Train-Test Split?
9. What is data leakage?
10. Which sklearn class is used for missing values?

===========================================================================
"""