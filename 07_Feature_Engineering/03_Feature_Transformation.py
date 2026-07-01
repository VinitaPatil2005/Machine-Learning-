"""
===========================================================================
                    FEATURE TRANSFORMATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Feature Transformation?
- Why Feature Transformation?
- Mathematical Transformation
- Log Transformation
- Square Root Transformation
- Reciprocal Transformation
- Standardization
- Normalization
- Real World Examples

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())

print("="*80)
print("                 FEATURE TRANSFORMATION")
print("="*80)
print()

"""
===========================================================================
WHAT IS FEATURE TRANSFORMATION?
===========================================================================

Feature Transformation converts existing features into
another representation that is more useful for Machine
Learning algorithms.

It helps improve model performance and makes data
easier to learn.
"""

# ==========================================================================
# Original Data
# ==========================================================================

print("Original Data")
print(df[["Age","Fare"]].head())
print()

# ==========================================================================
# Log Transformation
# ==========================================================================

df["Fare_Log"] = np.log1p(df["Fare"])

print(df[["Fare","Fare_Log"]].head())
print()

# ==========================================================================
# Square Root Transformation
# ==========================================================================

df["Fare_Sqrt"] = np.sqrt(df["Fare"])

print(df[["Fare","Fare_Sqrt"]].head())
print()

# ==========================================================================
# Reciprocal Transformation
# ==========================================================================

df["Fare_Reciprocal"] = 1 / (df["Fare"] + 1)

print(df[["Fare","Fare_Reciprocal"]].head())
print()

# ==========================================================================
# Standardization
# ==========================================================================

scaler = StandardScaler()

df["Age_Standard"] = scaler.fit_transform(df[["Age"]])

print(df[["Age","Age_Standard"]].head())
print()

# ==========================================================================
# Normalization
# ==========================================================================

minmax = MinMaxScaler()

df["Fare_Normalized"] = minmax.fit_transform(df[["Fare"]])

print(df[["Fare","Fare_Normalized"]].head())
print()

# ==========================================================================
# Histograms
# ==========================================================================

fig, axes = plt.subplots(2,2,figsize=(10,8))

sns.histplot(df["Fare"], kde=True, ax=axes[0,0])
axes[0,0].set_title("Original Fare")

sns.histplot(df["Fare_Log"], kde=True, ax=axes[0,1])
axes[0,1].set_title("Log Transformation")

sns.histplot(df["Fare_Sqrt"], kde=True, ax=axes[1,0])
axes[1,0].set_title("Square Root")

sns.histplot(df["Fare_Normalized"], kde=True, ax=axes[1,1])
axes[1,1].set_title("Normalization")

plt.tight_layout()
plt.show()

# ==========================================================================
# Boxplots
# ==========================================================================

plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Fare","Fare_Log"]])
plt.title("Before vs After Log Transformation")
plt.tight_layout()
plt.show()

"""
===========================================================================
WHEN TO USE WHICH TRANSFORMATION?
===========================================================================

Log Transformation

- Highly Right Skewed Data

------------------------------------------

Square Root

- Moderately Skewed Data

------------------------------------------

Reciprocal

- Extremely Large Values

------------------------------------------

StandardScaler

- Linear Models
- Logistic Regression
- SVM
- PCA

------------------------------------------

MinMaxScaler

- Neural Networks
- Deep Learning
"""

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

Salary

↓

Log Transformation

------------------------------------------

House Price

↓

Log Transformation

------------------------------------------

Customer Age

↓

Standardization

------------------------------------------

Pixel Values

↓

Normalization

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Check distribution before transformation.
- Handle missing values first.
- Use log transformation for skewed features.
- Fit scalers only on training data.
- Compare distributions before and after transformation.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not apply log to negative values.
2. Standardize after Train-Test Split.
3. Do not fit scalers on test data.
4. Avoid unnecessary transformations.
5. Always compare transformed data with original data.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Log
↓
Reduce Skewness

Square Root
↓
Moderate Skewness

Reciprocal
↓
Large Values

StandardScaler
↓
Mean = 0

MinMaxScaler
↓
0 to 1
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Transformation?
2. Why is Feature Transformation important?
3. When should Log Transformation be used?
4. Difference between Standardization and Normalization?
5. What is Reciprocal Transformation?
6. Which transformation reduces skewness?
7. Why use StandardScaler?
8. Why use MinMaxScaler?
9. Can transformations improve model accuracy?
10. Should transformations be fitted before Train-Test Split?
"""
