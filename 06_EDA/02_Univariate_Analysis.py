"""
===========================================================================
                    UNIVARIATE ANALYSIS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What is Univariate Analysis?
- Numerical Analysis
- Categorical Analysis
- Mean
- Median
- Mode
- Variance
- Standard Deviation
- Skewness
- Kurtosis
- value_counts()
- unique()
- nunique()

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
print("                    UNIVARIATE ANALYSIS")
print("=" * 80)

print()

"""
===========================================================================
                    WHAT IS UNIVARIATE ANALYSIS?
===========================================================================

Univariate Analysis is the analysis of a single variable.

Its purpose is to understand the distribution, central tendency and spread of one feature.

Examples

- Age Distribution
- Fare Distribution
- Survival Count
- Passenger Class Distribution
"""

"""
===========================================================================
                    NUMERICAL FEATURES
===========================================================================
"""

numerical = df.select_dtypes(include=["int64", "float64"])

print("Numerical Features")

print(numerical.columns)

print()

"""
===========================================================================
                    CATEGORICAL FEATURES
===========================================================================
"""

categorical = df.select_dtypes(include=["object"])

print("Categorical Features")

print(categorical.columns)

print()

"""
===========================================================================
                    DESCRIPTIVE STATISTICS
===========================================================================
"""

print(df.describe())

print()

"""
===========================================================================
                    MEAN
===========================================================================
"""

print("Mean Age")

print(df["Age"].mean())

print()

print("Mean Fare")

print(df["Fare"].mean())

print()

"""
===========================================================================
                    MEDIAN
===========================================================================
"""

print("Median Age")

print(df["Age"].median())

print()

print("Median Fare")

print(df["Fare"].median())

print()

"""
===========================================================================
                    MODE
===========================================================================
"""

print("Mode of Embarked")

print(df["Embarked"].mode())

print()

print("Mode of Passenger Class")

print(df["Pclass"].mode())

print()

"""
===========================================================================
                    VARIANCE
===========================================================================
"""

print("Variance of Age")

print(df["Age"].var())

print()

print("Variance of Fare")

print(df["Fare"].var())

print()

"""
===========================================================================
                    STANDARD DEVIATION
===========================================================================
"""

print("Standard Deviation of Age")

print(df["Age"].std())

print()

print("Standard Deviation of Fare")

print(df["Fare"].std())

print()

"""
===========================================================================
                    MINIMUM AND MAXIMUM
===========================================================================
"""

print("Minimum Age")

print(df["Age"].min())

print()

print("Maximum Age")

print(df["Age"].max())

print()

"""
===========================================================================
                    QUANTILES
===========================================================================
"""

print(df["Age"].quantile([0.25, 0.50, 0.75]))

print()

"""
===========================================================================
                    SKEWNESS
===========================================================================

Skewness measures the asymmetry of the data distribution.

Skewness = 0

- Symmetric Distribution

Skewness > 0

- Right Skewed

Skewness < 0

- Left Skewed
"""

print("Age Skewness")

print(df["Age"].skew())

print()

print("Fare Skewness")

print(df["Fare"].skew())

print()

"""
===========================================================================
                    KURTOSIS
===========================================================================

Kurtosis measures the heaviness of the tails of a distribution.

Higher Kurtosis

↓

More Extreme Values
"""

print("Age Kurtosis")

print(df["Age"].kurt())

print()

print("Fare Kurtosis")

print(df["Fare"].kurt())

print()

"""
===========================================================================
                    VALUE COUNTS
===========================================================================
"""

print("Passenger Class")

print(df["Pclass"].value_counts())

print()

print("Gender")

print(df["Sex"].value_counts())

print()

print("Embarked")

print(df["Embarked"].value_counts())

print()

"""
===========================================================================
                    UNIQUE VALUES
===========================================================================
"""

print("Unique Embarked Values")

print(df["Embarked"].unique())

print()

print("Number of Unique Values")

print(df["Embarked"].nunique())

print()

"""
===========================================================================
                    FREQUENCY DISTRIBUTION
===========================================================================
"""

print(df["Survived"].value_counts(normalize=True) * 100)

print()

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Hospital Dataset

Age
↓
Mean Age
↓
Median Age
↓
Disease Frequency
↓
Generate Business Insights
↓
Prepare for Machine Learning
"""

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Always inspect numerical and categorical features separately.
- Compare Mean and Median to identify skewness.
- Use value_counts() for categorical features.
- Use describe() for quick numerical summaries.
- Check skewness before selecting preprocessing techniques.
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Do not calculate Mean for categorical data.
2. Do not use value_counts() for continuous numerical analysis.
3. Do not ignore skewness before feature scaling.
4. Always handle missing values before calculating statistics.
5. Do not rely only on Mean; compare it with Median and Mode.
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Mean
↓
Average

----------------------------
Median
↓
Middle Value

----------------------------
Mode
↓
Most Frequent Value

----------------------------
Variance
↓
Spread of Data

----------------------------
Standard Deviation
↓
Average Spread

---------------------------
Skewness
↓
Shape of Distribution

----------------------------
Kurtosis
↓
Tail Distribution
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Univariate Analysis?
2. Why is Univariate Analysis important?
3. Difference between Mean, Median and Mode?
4. What is Variance?
5. What is Standard Deviation?
6. What is Skewness?
7. What is Kurtosis?
8. Difference between unique() and nunique()?
9. What is value_counts()?
10. How do you identify skewed data?
"""