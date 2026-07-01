"""
===========================================================================
                        HANDLING OUTLIERS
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

from scipy.stats import zscore

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("                    HANDLING OUTLIERS")
print("=" * 80)

print()

"""
===========================================================================
                        WHAT ARE OUTLIERS?
===========================================================================

Outliers are observations that are unusually
high or unusually low compared to the rest
of the data.

Example

Age

20
22
25
24
120

Here,

120 is an outlier.
"""

"""
===========================================================================
                    WHY HANDLE OUTLIERS?
===========================================================================

Outliers can

- Reduce Model Accuracy
- Affect Mean
- Affect Standard Deviation
- Mislead Machine Learning Algorithms

Algorithms affected

- Linear Regression
- Logistic Regression
- K-Means
- PCA
"""

"""
===========================================================================
                    SELECT NUMERICAL COLUMNS
===========================================================================
"""

data = df[["Age", "Fare"]].copy()

data = data.fillna(data.median())

print(data.head())

print()

"""
===========================================================================
                        DESCRIBE DATA
===========================================================================
"""

print(data.describe())

print()

"""
===========================================================================
                    IQR METHOD
===========================================================================

IQR = Q3 - Q1

Lower Limit = Q1 - 1.5 × IQR

Upper Limit = Q3 + 1.5 × IQR
"""

Q1 = data["Fare"].quantile(0.25)

Q3 = data["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

print("Q1 :", Q1)

print("Q3 :", Q3)

print("IQR :", IQR)

print("Lower Limit :", lower_limit)

print("Upper Limit :", upper_limit)

print()

"""
===========================================================================
                    DETECT OUTLIERS USING IQR
===========================================================================
"""

outliers = data[

    (data["Fare"] < lower_limit) |

    (data["Fare"] > upper_limit)

]

print("Number of Outliers")

print(len(outliers))

print()

print(outliers.head())

print()

"""
===========================================================================
                    REMOVE OUTLIERS
===========================================================================
"""

clean_data = data[

    (data["Fare"] >= lower_limit) &

    (data["Fare"] <= upper_limit)

]

print("Original Shape")

print(data.shape)

print()

print("After Removing Outliers")

print(clean_data.shape)

print()

"""
===========================================================================
                    Z-SCORE METHOD
===========================================================================

Formula

Z = (x - Mean) / Standard Deviation

Rule

|Z| > 3

↓

Outlier
"""

data["Z_Score"] = zscore(data["Fare"])

print(data.head())

print()

"""
===========================================================================
                    DETECT OUTLIERS USING Z-SCORE
===========================================================================
"""

z_outliers = data[

    np.abs(data["Z_Score"]) > 3

]

print("Outliers using Z-Score")

print(z_outliers.head())

print()

"""
===========================================================================
                    CAPPING OUTLIERS
===========================================================================

Instead of removing,

replace values above the upper limit
with the upper limit.
"""

capped_data = data.copy()

capped_data["Fare"] = np.where(

    capped_data["Fare"] > upper_limit,

    upper_limit,

    capped_data["Fare"]

)

print(capped_data.head())

print()

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Employee Dataset

Salary

25000

30000

45000

50000

2000000

Salary = 2000000
↓
Outlier

Can affect

- Average Salary
- Linear Regression

Handle using

- IQR
- Z-Score
- Capping

===========================================================================
                    WHEN TO USE WHICH METHOD?
===========================================================================

IQR Method

- Most Common
- Skewed Data

------------------------------------

Z-Score

- Normally Distributed Data

------------------------------------

Capping

- Preserve Dataset Size
- Replace Extreme Values

===========================================================================
                            ERRORS
===========================================================================

1. Do not remove outliers without understanding the data.
2. Some outliers are genuine observations.
3. IQR works better for skewed data.
4. Z-Score assumes approximately normal distribution.
5. Removing too many outliers may reduce useful information.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is an outlier?
2. Why are outliers harmful?
3. What is the IQR method?
4. What is the Z-Score method?
5. Difference between IQR and Z-Score?
6. What is capping?
7. When should you remove outliers?
8. Which ML algorithms are affected by outliers?
9. Does Decision Tree get affected by outliers?
10. Which method is preferred for skewed datasets?

===========================================================================
"""