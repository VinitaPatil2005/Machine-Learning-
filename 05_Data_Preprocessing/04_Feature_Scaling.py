"""
===========================================================================
                        FEATURE SCALING
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import Normalizer

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("                    FEATURE SCALING")
print("="*80)

print()

"""
===========================================================================
                    WHAT IS FEATURE SCALING?
===========================================================================

Feature Scaling is the process of bringing numerical
features to a similar range.

Example

Age        Fare

22         7.25

38         71.28

80         512.32

Here,

Fare values are much larger than Age values.

Scaling makes them comparable.
"""

"""
===========================================================================
                    WHY FEATURE SCALING?
===========================================================================

Many Machine Learning algorithms calculate distance.

Examples

- KNN
- K-Means
- SVM
- PCA
- Neural Networks

Without scaling, features with larger values dominate
the learning process.
"""

"""
===========================================================================
                    SELECT NUMERICAL COLUMNS
===========================================================================
"""

data = df[["Age", "Fare"]].copy()

data = data.fillna(data.median())

print("Original Data")

print(data.head())

print()

"""
===========================================================================
                    STANDARD SCALER
===========================================================================

Formula

z = (x - mean) / standard deviation

Output

- Mean ≈ 0
- Standard Deviation ≈ 1

Most commonly used scaler.
"""

standard = StandardScaler()

scaled_standard = standard.fit_transform(data)

scaled_standard = pd.DataFrame(

    scaled_standard,

    columns=data.columns

)

print("Standard Scaler")

print(scaled_standard.head())

print()

"""
===========================================================================
                    MIN MAX SCALER
===========================================================================

Range

0 to 1

Useful for

- Neural Networks
- Deep Learning
"""

minmax = MinMaxScaler()

scaled_minmax = minmax.fit_transform(data)

scaled_minmax = pd.DataFrame(

    scaled_minmax,

    columns=data.columns

)

print("MinMax Scaler")

print(scaled_minmax.head())

print()

"""
===========================================================================
                    ROBUST SCALER
===========================================================================

Uses

- Median
- IQR

Suitable when Dataset contains Outliers.
"""

robust = RobustScaler()

scaled_robust = robust.fit_transform(data)

scaled_robust = pd.DataFrame(

    scaled_robust,

    columns=data.columns

)

print("Robust Scaler")

print(scaled_robust.head())

print()

"""
===========================================================================
                    MAX ABS SCALER
===========================================================================

Scales values using Maximum Absolute Value.
Useful for sparse datasets.
"""

maxabs = MaxAbsScaler()

scaled_maxabs = maxabs.fit_transform(data)

scaled_maxabs = pd.DataFrame(

    scaled_maxabs,

    columns=data.columns

)

print("MaxAbs Scaler")

print(scaled_maxabs.head())

print()

"""
===========================================================================
                    NORMALIZER
===========================================================================

Normalizes each row individually.

Mostly used in

- Text Data
- Recommendation Systems
"""

normalizer = Normalizer()

scaled_normal = normalizer.fit_transform(data)

scaled_normal = pd.DataFrame(

    scaled_normal,

    columns=data.columns

)

print("Normalizer")

print(scaled_normal.head())

print()

"""
===========================================================================
                    COMPARISON
===========================================================================

StandardScaler

- Mean = 0
- Std = 1

------------------------------------

MinMaxScaler

- Range = 0 to 1

------------------------------------

RobustScaler

- Uses Median
- Handles Outliers

------------------------------------

MaxAbsScaler

- Maximum Absolute Value = 1

------------------------------------

Normalizer

- Normalizes each row

===========================================================================
                    WHICH SCALER SHOULD YOU USE?
===========================================================================

StandardScaler

- Logistic Regression
- Linear Regression
- PCA
- SVM

------------------------------------------------
MinMaxScaler

- Neural Networks
- Deep Learning

------------------------------------------------
RobustScaler

- Dataset with Outliers

------------------------------------------------
MaxAbsScaler

- Sparse Data

------------------------------------------------
Normalizer

- Text Classification
- Recommendation Systems

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Customer Dataset

Age

18
35
60

------------------------------------------------
Salary

25000
500000
900000

Salary values are much larger.

Scaling prevents Salary from dominating the Machine Learning algorithm.

===========================================================================
                            ERRORS
===========================================================================

1. Do not scale categorical columns.
2. Perform Train-Test Split before Feature Scaling.
3. Fit the scaler only on the training data.
4. Use the same fitted scaler to transform the test data.
5. Do not use MinMaxScaler when many outliers are present.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Scaling?
2. Why is Feature Scaling required?
3. Difference between Normalization and Standardization?
4. When should you use StandardScaler?
5. When should you use MinMaxScaler?
6. Which scaler handles outliers better?
7. What is RobustScaler?
8. Which algorithms require Feature Scaling?
9. Why should scaling be performed after Train-Test Split?
10. Does Decision Tree require Feature Scaling?

===========================================================================
"""