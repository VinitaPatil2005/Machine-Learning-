"""
===========================================================================
                        FEATURE CREATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Feature Creation?
- Mathematical Features
- Ratio Features
- Interaction Features
- Boolean Features
- Aggregation Features
- Domain Based Features
- Titanic Examples

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("="*80)
print("                     FEATURE CREATION")
print("="*80)
print()

"""
===========================================================================
WHAT IS FEATURE CREATION?
===========================================================================

Feature Creation is the process of creating new
features from existing data.

Good engineered features can improve model
performance significantly.
"""

# ==========================================================================
# Family Size
# ==========================================================================

df["Family_Size"] = df["SibSp"] + df["Parch"] + 1

print(df[["SibSp","Parch","Family_Size"]].head())
print()

# ==========================================================================
# Is Alone
# ==========================================================================

df["Is_Alone"] = (df["Family_Size"] == 1).astype(int)

print(df[["Family_Size","Is_Alone"]].head())
print()

# ==========================================================================
# Age Group
# ==========================================================================

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,12,18,35,60,100],
    labels=["Child","Teen","Young Adult","Adult","Senior"]
)

print(df[["Age","Age_Group"]].head())
print()

# ==========================================================================
# Fare Per Person
# ==========================================================================

df["Fare_Per_Person"] = df["Fare"] / df["Family_Size"]

print(df[["Fare","Family_Size","Fare_Per_Person"]].head())
print()

# ==========================================================================
# Child Indicator
# ==========================================================================

df["Is_Child"] = (df["Age"] < 18).astype(int)

print(df[["Age","Is_Child"]].head())
print()

# ==========================================================================
# High Fare Indicator
# ==========================================================================

fare_threshold = df["Fare"].median()

df["High_Fare"] = (df["Fare"] > fare_threshold).astype(int)

print(df[["Fare","High_Fare"]].head())
print()

# ==========================================================================
# Interaction Feature
# ==========================================================================

df["Age_Fare"] = df["Age"] * df["Fare"]

print(df[["Age","Fare","Age_Fare"]].head())
print()

# ==========================================================================
# Aggregation Feature
# ==========================================================================

avg_fare = df.groupby("Pclass")["Fare"].transform("mean")

df["Avg_Fare_By_Class"] = avg_fare

print(df[["Pclass","Fare","Avg_Fare_By_Class"]].head())
print()

# ==========================================================================
# Visualizations
# ==========================================================================

plt.figure(figsize=(7,4))
sns.countplot(data=df,x="Age_Group")
plt.title("Age Group Distribution")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.boxplot(data=df,x="Pclass",y="Fare_Per_Person")
plt.title("Fare Per Person by Passenger Class")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.scatterplot(data=df,x="Family_Size",y="Fare",hue="Survived")
plt.title("Family Size vs Fare")
plt.tight_layout()
plt.show()

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

Banking

Salary
Loan

↓

Loan_to_Salary_Ratio

------------------------------------------------

Retail

Quantity
Price

↓

Total_Amount

------------------------------------------------

Healthcare

Weight
Height

↓

BMI

------------------------------------------------

E-Commerce

Order Date

↓

Day
Month
Weekend

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Create meaningful features.
- Use domain knowledge.
- Avoid duplicate features.
- Test whether new features improve performance.
- Keep feature names descriptive.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not create random features.
2. Avoid data leakage.
3. Do not create highly redundant features.
4. Validate engineered features before training.
5. Remove features that add no value.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Feature Creation
↓
New Features

Ratio Feature
↓
Division

Interaction Feature
↓
Multiply Features

Boolean Feature
↓
0 or 1

Aggregation Feature
↓
Group Statistics
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Creation?
2. Why is Feature Creation important?
3. What are interaction features?
4. What are ratio features?
5. What are aggregation features?
6. What is a boolean feature?
7. Why use domain knowledge?
8. Can Feature Creation improve accuracy?
9. What is data leakage during Feature Engineering?
10. Give real-world examples of Feature Creation.
"""
