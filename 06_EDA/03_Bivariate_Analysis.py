"""
===========================================================================
                    BIVARIATE ANALYSIS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What is Bivariate Analysis?
- Numerical vs Numerical
- Numerical vs Categorical
- Categorical vs Categorical
- Correlation
- Covariance
- Crosstab
- Pivot Table
- GroupBy Analysis
- Business Insights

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
print("                     BIVARIATE ANALYSIS")
print("=" * 80)

print()

"""
===========================================================================
                    WHAT IS BIVARIATE ANALYSIS?
===========================================================================

Bivariate Analysis studies the relationship
between two variables.

Purpose

- Find relationships
- Compare variables
- Discover patterns
- Generate insights

Examples

Age vs Fare

Sex vs Survival

Pclass vs Fare
"""

"""
===========================================================================
                    TYPES OF BIVARIATE ANALYSIS
===========================================================================

1. Numerical vs Numerical

Example

Age vs Fare

--------------------------------------------

2. Numerical vs Categorical

Example

Age vs Sex

Fare vs Passenger Class

--------------------------------------------

3. Categorical vs Categorical

Example

Sex vs Survival

Embarked vs Passenger Class
"""

"""
===========================================================================
                    CORRELATION
===========================================================================

Correlation measures the strength
of relationship between two variables.

Range

-1  to  +1

+1

Perfect Positive Correlation

0

No Correlation

-1

Perfect Negative Correlation
"""

print("Correlation Between Age and Fare")

print(df[["Age","Fare"]].corr())

print()

"""
===========================================================================
                    COVARIANCE
===========================================================================

Covariance shows whether two variables
move together.

Positive

↓

Increase Together

Negative

↓

Move Opposite
"""

print("Covariance")

print(df[["Age","Fare"]].cov())

print()

"""
===========================================================================
                    GROUPBY ANALYSIS
===========================================================================

Average Fare by Passenger Class
"""

print(df.groupby("Pclass")["Fare"].mean())

print()

"""
===========================================================================
                    AVERAGE AGE BY GENDER
===========================================================================
"""

print(df.groupby("Sex")["Age"].mean())

print()

"""
===========================================================================
                    SURVIVAL RATE BY GENDER
===========================================================================
"""

print(df.groupby("Sex")["Survived"].mean())

print()

"""
===========================================================================
                    SURVIVAL RATE BY CLASS
===========================================================================
"""

print(df.groupby("Pclass")["Survived"].mean())

print()

"""
===========================================================================
                    GROUPBY MULTIPLE COLUMNS
===========================================================================
"""

print(

df.groupby(

["Pclass","Sex"]

)["Survived"].mean()

)

print()

"""
===========================================================================
                    CROSSTAB
===========================================================================

Shows frequency distribution
between two categorical variables.
"""

table = pd.crosstab(

df["Sex"],

df["Survived"]

)

print(table)

print()

"""
===========================================================================
                    NORMALIZED CROSSTAB
===========================================================================
"""

table = pd.crosstab(

df["Sex"],

df["Survived"],

normalize="index"

)

print(table)

print()

"""
===========================================================================
                    PIVOT TABLE
===========================================================================

Average Fare

Passenger Class Wise
"""

pivot = pd.pivot_table(

df,

values="Fare",

index="Pclass",

aggfunc="mean"

)

print(pivot)

print()

"""
===========================================================================
                    MULTIPLE AGGREGATIONS
===========================================================================
"""

summary = df.groupby("Pclass")["Fare"].agg(

["mean","median","min","max","count"]

)

print(summary)

print()

"""
===========================================================================
                    RELATIONSHIP ANALYSIS
===========================================================================
"""

print("Average Age by Passenger Class")

print(

df.groupby("Pclass")["Age"].mean()

)

print()

print("Average Fare by Embarked")

print(

df.groupby("Embarked")["Fare"].mean()

)

print()

"""
===========================================================================
                    FILTERED ANALYSIS
===========================================================================
"""

female = df[df["Sex"]=="female"]

print(

female.groupby("Pclass")["Survived"].mean()

)

print()

"""
===========================================================================
                    BUSINESS INSIGHTS
===========================================================================

Insight 1

Female passengers have a higher
survival rate.

------------------------------------------------

Insight 2

First Class passengers paid
higher fares.

------------------------------------------------

Insight 3

Passenger Class influences
survival probability.

------------------------------------------------

Insight 4

Fare and Passenger Class
are strongly related.
"""

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Customer Dataset

Income

↓

Purchase Amount

↓

Analyze Correlation

------------------------------------------------

Department

↓

Average Salary

↓

GroupBy

------------------------------------------------

Gender

↓

Promotion

↓

Crosstab

------------------------------------------------

Generate Business Insights
"""

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Compare numerical variables using correlation.
- Compare categorical variables using crosstab.
- Use GroupBy for business summaries.
- Use Pivot Tables for reporting.
- Interpret relationships instead of memorizing numbers.
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Correlation does not imply causation.
2. Do not calculate correlation on categorical text columns.
3. Missing values should be handled before correlation analysis.
4. Covariance values depend on feature scale.
5. Always interpret results using domain knowledge.
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Correlation
↓
Relationship

----------------------------
Covariance
↓
Direction

----------------------------
GroupBy
↓
Summary

----------------------------
Crosstab
↓
Frequency Table

----------------------------
Pivot Table
↓
Business Report
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Bivariate Analysis?
2. Difference between Univariate and Bivariate Analysis?
3. What is Correlation?
4. What is Covariance?
5. Difference between Correlation and Covariance?
6. What is Crosstab?
7. What is Pivot Table?
8. Why is GroupBy used?
9. What does Correlation = 1 mean?
10. Does Correlation imply causation?
"""