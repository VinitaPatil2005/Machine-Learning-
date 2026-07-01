"""
===========================================================================
                INTRODUCTION TO FEATURE ENGINEERING
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Feature Engineering?
- Why Feature Engineering?
- Types of Feature Engineering
- Feature Engineering Workflow
- Feature Creation
- Real World Example

===========================================================================
"""

import pandas as pd

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("              INTRODUCTION TO FEATURE ENGINEERING")
print("=" * 80)
print()

print(df.head())
print()

"""
===========================================================================
WHAT IS FEATURE ENGINEERING?
===========================================================================

Feature Engineering is the process of creating,
transforming and selecting useful features from
raw data to improve Machine Learning models.

Good features usually improve model performance
more than changing algorithms.
"""

"""
===========================================================================
WHY FEATURE ENGINEERING?
===========================================================================

- Improves model accuracy
- Makes patterns easier to learn
- Reduces noise
- Helps feature selection
- Improves generalization
"""

"""
===========================================================================
TYPES OF FEATURE ENGINEERING
===========================================================================

1. Feature Creation
2. Feature Transformation
3. Feature Extraction
4. Feature Selection
"""

"""
===========================================================================
FEATURE ENGINEERING WORKFLOW
===========================================================================

Raw Data
↓

Data Cleaning
↓

EDA
↓

Feature Engineering
↓

Machine Learning
"""

# ==========================================================================
# Example 1 : Age Group
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,18,60,100],
    labels=["Child","Adult","Senior"]
)

print("Age Group")
print(df[["Age","Age_Group"]].head())
print()

# ==========================================================================
# Example 2 : Family Size
# ==========================================================================

df["Family_Size"] = df["SibSp"] + df["Parch"] + 1

print("Family Size")
print(df[["SibSp","Parch","Family_Size"]].head())
print()

# ==========================================================================
# Example 3 : Is Alone
# ==========================================================================

df["Is_Alone"] = (df["Family_Size"] == 1).astype(int)

print("Is Alone")
print(df[["Family_Size","Is_Alone"]].head())
print()

"""
===========================================================================
REAL WORLD EXAMPLE
===========================================================================

Customer Dataset

Salary
Loan

↓

Loan_to_Income_Ratio

↓

Better Prediction

------------------------------------------------

E-Commerce

Order Date

↓

Month
Day
Weekend

↓

Better Sales Forecasting
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Create meaningful features.
- Remove redundant features.
- Validate feature importance.
- Use domain knowledge.
- Keep features interpretable.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not create unnecessary features.
2. Avoid data leakage.
3. Validate engineered features.
4. Remove redundant features.
5. Perform Feature Engineering after EDA.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Feature Creation
↓
New Columns

Transformation
↓
Modify Values

Extraction
↓
Useful Information

Selection
↓
Best Features
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Engineering?
2. Why is Feature Engineering important?
3. What are the types of Feature Engineering?
4. What is Feature Creation?
5. What is Feature Transformation?
6. What is Feature Extraction?
7. What is Feature Selection?
8. Why is Feature Engineering performed after EDA?
9. Can Feature Engineering improve model accuracy?
10. Which is more important: features or algorithms?
"""
