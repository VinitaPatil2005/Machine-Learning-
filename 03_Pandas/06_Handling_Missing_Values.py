"""
===========================================================================
                    HANDLING MISSING VALUES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Pandas
# ==========================================================================

import pandas as pd

# ==========================================================================
# Read Titanic Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print(df.head())

print()


"""
===========================================================================
                    WHAT ARE MISSING VALUES?
===========================================================================

Missing values represent unavailable or unknown data.

Common representations
-NaN
-None
-NULL

Missing values affect

- Data Analysis
- Machine Learning Models

Therefore, they should be handled before training models.

===========================================================================
                        isnull()
===========================================================================

Returns True where values are missing.
"""

print("="*70)
print("MISSING VALUES")
print("="*70)

print(df.isnull())

print()


"""
===========================================================================
                    COUNT MISSING VALUES
===========================================================================
"""

print(df.isnull().sum())

print()


"""
===========================================================================
                    TOTAL MISSING VALUES
===========================================================================
"""

print("Total Missing Values")

print(df.isnull().sum().sum())

print()


"""
===========================================================================
                    notnull()
===========================================================================

Returns True where values are present.
"""

print(df.notnull())

print()


"""
===========================================================================
                    ROWS WITH MISSING VALUES
===========================================================================
"""

print(

df[df["Age"].isnull()]

)

print()


"""
===========================================================================
                    ROWS WITHOUT MISSING VALUES
===========================================================================
"""

print(

df[df["Age"].notnull()]

)

print()


"""
===========================================================================
                        dropna()
===========================================================================

Removes missing values.

Default

Removes rows.
"""

print("="*70)
print("DROP ROWS")
print("="*70)

print(df.dropna())

print()


"""
===========================================================================
                dropna(axis=1)
===========================================================================

Removes columns containing missing values.
"""

print(df.dropna(axis=1))

print()


"""
===========================================================================
                dropna(subset)
===========================================================================

Removes rows only if selected columns contain NaN.
"""

print(

df.dropna(

subset=["Age"]

)

)

print()


"""
===========================================================================
                        fillna()
===========================================================================

Replace missing values.

Example

Age

↓

Average Age
"""

age_mean = df["Age"].mean()

print("Mean Age")

print(age_mean)

print()

df["Age"] = df["Age"].fillna(age_mean)

print(df["Age"])

print()


"""
===========================================================================
                Fill with Median
===========================================================================

Median is preferred when outliers exist.
"""

fare_median = df["Fare"].median()

df["Fare"] = df["Fare"].fillna(fare_median)

print(df["Fare"])

print()


"""
===========================================================================
                Fill with Mode
===========================================================================

Useful for Categorical Data.
"""

mode_value = df["Embarked"].mode()[0]

df["Embarked"] = df["Embarked"].fillna(mode_value)

print(df["Embarked"])

print()


"""
===========================================================================
                Forward Fill
===========================================================================

Copies previous value.

Syntax

ffill()
"""

print(

df.fillna(

method="ffill"

)

)

print()


"""
===========================================================================
                Backward Fill
===========================================================================

Copies next value.

Syntax

bfill()
"""

print(

df.fillna(

method="bfill"

)

)

print()


"""
===========================================================================
                    interpolate()
===========================================================================

Fills missing numerical values
using interpolation.
"""

print(

df["Age"].interpolate()

)

print()


"""
===========================================================================
                    replace()
===========================================================================

Replace specific values.
"""

print(

df.replace(

"male",

"M"

)

)

print()


"""
===========================================================================
                    CHECK AGAIN
===========================================================================

Verify missing values after cleaning.
"""

print(df.isnull().sum())

print()


"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Suppose

Customer Dataset
Age
Salary
City
Some values are missing.
Before applying
Linear Regression
Random Forest
Neural Networks
we clean missing values.

Otherwise,
many ML algorithms will fail.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.What are missing values?
2.Difference between isnull() and notnull()?
3.Difference between dropna() and fillna()?
4.Mean vs Median?
5.Why use Mode?
6.When should we drop columns?
7.What is Forward Fill?
8.What is Backward Fill?
9.What is Interpolation?
10.How do you check missing values?

===========================================================================
"""