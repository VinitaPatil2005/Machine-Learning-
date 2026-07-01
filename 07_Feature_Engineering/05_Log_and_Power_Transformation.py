"""
===========================================================================
                LOG AND POWER TRANSFORMATIONS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What are Power Transformations?
- Why Power Transformations?
- Log Transformation
- Log1p Transformation
- Square Transformation
- Square Root Transformation
- Cube Root Transformation
- Box-Cox Transformation
- Yeo-Johnson Transformation
- Skewness Comparison

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import PowerTransformer

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Age"] = df["Age"].fillna(df["Age"].median())

print("=" * 80)
print("              LOG AND POWER TRANSFORMATIONS")
print("=" * 80)
print()

"""
===========================================================================
WHAT ARE POWER TRANSFORMATIONS?
===========================================================================

Power Transformations change the distribution of
numerical features.

Objectives

- Reduce Skewness
- Reduce Effect of Outliers
- Improve Normality
- Improve Model Performance
"""

print("Original Skewness")
print(df[["Age","Fare"]].skew())
print()

# ==========================================================================
# Log Transformation
# ==========================================================================

df["Fare_Log"] = np.log(df["Fare"] + 1)

print(df[["Fare","Fare_Log"]].head())
print()

# ==========================================================================
# Log1p Transformation
# ==========================================================================

df["Fare_Log1p"] = np.log1p(df["Fare"])

print(df[["Fare","Fare_Log1p"]].head())
print()

# ==========================================================================
# Square Transformation
# ==========================================================================

df["Age_Square"] = np.square(df["Age"])

# ==========================================================================
# Square Root Transformation
# ==========================================================================

df["Fare_Sqrt"] = np.sqrt(df["Fare"])

# ==========================================================================
# Cube Root Transformation
# ==========================================================================

df["Fare_CubeRoot"] = np.cbrt(df["Fare"])

# ==========================================================================
# Box-Cox Transformation
# ==========================================================================

boxcox = PowerTransformer(method="box-cox")

positive = df[["Fare"]] + 1

df["Fare_BoxCox"] = boxcox.fit_transform(positive)

# ==========================================================================
# Yeo-Johnson Transformation
# ==========================================================================

yeo = PowerTransformer(method="yeo-johnson")

df["Age_YeoJohnson"] = yeo.fit_transform(df[["Age"]])

# ==========================================================================
# Skewness Comparison
# ==========================================================================

print("Skewness Comparison")

cols = [
    "Fare",
    "Fare_Log",
    "Fare_Log1p",
    "Fare_Sqrt",
    "Fare_CubeRoot",
    "Fare_BoxCox"
]

print(df[cols].skew())

print()

# ==========================================================================
# Histograms
# ==========================================================================

fig, axes = plt.subplots(2,3,figsize=(15,8))

plots = [
    ("Fare","Original"),
    ("Fare_Log","Log"),
    ("Fare_Log1p","Log1p"),
    ("Fare_Sqrt","Square Root"),
    ("Fare_CubeRoot","Cube Root"),
    ("Fare_BoxCox","Box-Cox")
]

for ax,(col,title) in zip(axes.flat,plots):
    sns.histplot(df[col],kde=True,ax=ax)
    ax.set_title(title)

plt.tight_layout()
plt.show()

# ==========================================================================
# Boxplots
# ==========================================================================

plt.figure(figsize=(10,5))

sns.boxplot(
    data=df[
        [
            "Fare",
            "Fare_Log",
            "Fare_Sqrt",
            "Fare_BoxCox"
        ]
    ]
)

plt.title("Transformation Comparison")
plt.tight_layout()
plt.show()

"""
===========================================================================
WHEN TO USE WHICH?
===========================================================================

Log

- Highly Right Skewed Data

----------------------------------------

Square Root

- Moderate Skewness

----------------------------------------

Cube Root

- Larger Range

----------------------------------------

Box-Cox

- Positive Values Only

----------------------------------------

Yeo-Johnson

- Positive and Negative Values
"""

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

Salary
↓

Log Transformation

----------------------------------------

House Price
↓

Box-Cox

----------------------------------------

Medical Expenses
↓

Log1p

----------------------------------------

Income
↓

Yeo-Johnson

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Check skewness before transformation.
- Compare before and after distributions.
- Use Box-Cox only for positive values.
- Use Yeo-Johnson when negative values exist.
- Fit transformations only on training data.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not apply log to negative values.
2. Box-Cox cannot handle zero or negative numbers.
3. Always compare skewness before and after transformation.
4. Avoid unnecessary transformations.
5. Transform training data before test data using the same transformer.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Log
↓
Right Skew

Log1p
↓
Handles Zero

Square Root
↓
Moderate Skew

Box-Cox
↓
Positive Values

Yeo-Johnson
↓
Positive & Negative
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is a Power Transformation?
2. Why is Log Transformation used?
3. Difference between log() and log1p()?
4. What is Box-Cox Transformation?
5. What is Yeo-Johnson Transformation?
6. When should Box-Cox be used?
7. When should Yeo-Johnson be used?
8. Which transformation reduces skewness?
9. How do you compare transformations?
10. Why should transformations be fitted only on training data?
"""
