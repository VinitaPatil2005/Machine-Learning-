"""
===========================================================================
                    MULTIVARIATE ANALYSIS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What is Multivariate Analysis?
- GroupBy with Multiple Columns
- Multi-level Aggregation
- Pivot Table
- Crosstab
- Multiple Aggregation Functions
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
print("                    MULTIVARIATE ANALYSIS")
print("=" * 80)

print()

"""
===========================================================================
                    WHAT IS MULTIVARIATE ANALYSIS?
===========================================================================

Multivariate Analysis studies the relationship
between three or more variables simultaneously.

Examples

- Passenger Class + Gender + Survival
- Passenger Class + Fare + Survival
- Embarked + Passenger Class + Age

Purpose

- Discover hidden patterns
- Compare multiple variables
- Generate business insights
"""

"""
===========================================================================
                GROUPBY MULTIPLE COLUMNS
===========================================================================
"""

print("Survival Rate by Passenger Class and Gender")

print()

result = df.groupby(

    ["Pclass","Sex"]

)["Survived"].mean()

print(result)

print()

"""
===========================================================================
                MULTIPLE AGGREGATION
===========================================================================
"""

summary = df.groupby(

    ["Pclass","Sex"]

).agg(

{

"Age":["mean","median","max"],

"Fare":["mean","sum","max"],

"Survived":"mean"

}

)

print(summary)

print()

"""
===========================================================================
                GROUP SIZE
===========================================================================
"""

print("Passengers in Each Group")

print()

print(

df.groupby(

["Pclass","Sex"]

).size()

)

print()

"""
===========================================================================
                PIVOT TABLE
===========================================================================
"""

pivot = pd.pivot_table(

df,

values="Fare",

index="Pclass",

columns="Sex",

aggfunc="mean"

)

print(pivot)

print()

"""
===========================================================================
                MULTI LEVEL PIVOT TABLE
===========================================================================
"""

pivot = pd.pivot_table(

df,

values="Fare",

index=["Pclass","Embarked"],

columns="Sex",

aggfunc="mean"

)

print(pivot)

print()

"""
===========================================================================
                CROSSTAB
===========================================================================
"""

table = pd.crosstab(

index=[

df["Pclass"],

df["Sex"]

],

columns=df["Survived"]

)

print(table)

print()

"""
===========================================================================
                NORMALIZED CROSSTAB
===========================================================================
"""

table = pd.crosstab(

index=[

df["Pclass"],

df["Sex"]

],

columns=df["Survived"],

normalize="index"

)

print(table)

print()

"""
===========================================================================
                MULTIPLE GROUP ANALYSIS
===========================================================================
"""

print(

df.groupby(

["Embarked","Pclass"]

)["Fare"].mean()

)

print()

print(

df.groupby(

["Embarked","Sex"]

)["Age"].mean()

)

print()

"""
===========================================================================
                MULTIPLE STATISTICS
===========================================================================
"""

statistics = df.groupby(

["Pclass","Sex"]

)["Fare"].describe()

print(statistics)

print()

"""
===========================================================================
                SORTING GROUP RESULTS
===========================================================================
"""

result = df.groupby(

"Pclass"

)["Fare"].mean().sort_values(

ascending=False

)

print(result)

print()

"""
===========================================================================
                TOP PASSENGERS BY CLASS
===========================================================================
"""

top = df.groupby(

"Pclass"

).apply(

lambda x:

x.nlargest(

3,

"Fare"

)

)

print(top)

print()

"""
===========================================================================
                FILTERED ANALYSIS
===========================================================================
"""

female = df[df["Sex"]=="female"]

print(

female.groupby(

"Embarked"

)["Survived"].mean()

)

print()

"""
===========================================================================
                    BUSINESS INSIGHTS
===========================================================================

Insight 1

First Class Female passengers
have the highest survival rate.

------------------------------------------------

Insight 2

Average Fare increases
with Passenger Class.

------------------------------------------------

Insight 3

Embarked location influences
average Fare.

------------------------------------------------

Insight 4

Passenger Class and Gender
together affect Survival.
"""

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Retail Dataset

Region

Category

Sales

↓

Average Sales by

Region + Category

------------------------------------------------

Hospital Dataset

Department

Gender

Age

↓

Average Age by

Department + Gender

------------------------------------------------

HR Dataset

Department

Gender

Salary

↓

Average Salary by

Department + Gender
"""

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Use GroupBy for multiple variables.
- Use Pivot Tables for reporting.
- Use Crosstab for categorical analysis.
- Use agg() for multiple statistics.
- Interpret patterns instead of memorizing values.
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Too many grouping columns can make results difficult to interpret.
2. Missing values should be handled before multivariate analysis.
3. Always choose meaningful aggregation functions.
4. Avoid creating unnecessary Pivot Tables.
5. Focus on insights rather than raw numbers.
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Multivariate
↓
Three or More Variables

----------------------------

GroupBy
↓
Analysis

----------------------------

Pivot Table
↓
Summary Report

----------------------------

Crosstab
↓
Frequency

----------------------------

agg()
↓
Multiple Statistics
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Multivariate Analysis?
2. Difference between Bivariate and Multivariate Analysis?
3. Why use GroupBy with multiple columns?
4. What is a Multi-level Pivot Table?
5. What is Multi-index?
6. Why use agg()?
7. Difference between Pivot Table and Crosstab?
8. What is describe() after GroupBy?
9. How do you analyze multiple variables together?
10. Why is Multivariate Analysis important?
"""