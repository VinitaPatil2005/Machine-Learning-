"""
===========================================================================
                    FEATURE RELATIONSHIPS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What are Feature Relationships?
- Numerical vs Numerical
- Numerical vs Categorical
- Categorical vs Categorical
- Pair Plot
- Scatter Plot
- Box Plot
- Violin Plot
- Strip Plot
- Swarm Plot
- Redundant Features
- Constant Features
- Low Variance Features
- Feature Selection Basics

===========================================================================
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("="*80)
print("                  FEATURE RELATIONSHIPS")
print("="*80)
print()

"""
===========================================================================
                    WHAT ARE FEATURE RELATIONSHIPS?
===========================================================================

Feature Relationship Analysis studies how different
features interact with each other and with the target.

It helps in

- Understanding dependencies
- Selecting useful features
- Removing redundant features
- Improving model performance

"""

# ==========================================================================
# Scatter Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.scatterplot(data=df,x="Age",y="Fare",hue="Survived")
plt.title("Age vs Fare")
plt.tight_layout()
plt.show()

# ==========================================================================
# Pair Plot
# ==========================================================================

sns.pairplot(
    df[["Age","Fare","Pclass","Survived"]].dropna(),
    hue="Survived"
)
plt.show()

# ==========================================================================
# Box Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="Pclass",y="Fare")
plt.title("Fare by Passenger Class")
plt.tight_layout()
plt.show()

# ==========================================================================
# Violin Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.violinplot(data=df,x="Sex",y="Age")
plt.title("Age Distribution by Gender")
plt.tight_layout()
plt.show()

# ==========================================================================
# Strip Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.stripplot(data=df,x="Pclass",y="Age",jitter=True)
plt.title("Age by Passenger Class")
plt.tight_layout()
plt.show()

# ==========================================================================
# Swarm Plot
# ==========================================================================

sample=df.sample(min(300,len(df)),random_state=42)

plt.figure(figsize=(8,5))
sns.swarmplot(data=sample,x="Survived",y="Fare")
plt.title("Fare Distribution by Survival")
plt.tight_layout()
plt.show()

# ==========================================================================
# GroupBy Analysis
# ==========================================================================

print("Average Fare by Passenger Class")
print(df.groupby("Pclass")["Fare"].mean())
print()

print("Average Age by Gender")
print(df.groupby("Sex")["Age"].mean())
print()

print("Survival Rate by Passenger Class")
print(df.groupby("Pclass")["Survived"].mean())
print()

print("Survival Rate by Gender")
print(df.groupby("Sex")["Survived"].mean())
print()

"""
===========================================================================
                    REDUNDANT FEATURES
===========================================================================

Redundant Features provide similar information.

Example

Age_Years

Age_Months

One of them can be removed.

High correlation often indicates redundancy.
"""

"""
===========================================================================
                    CONSTANT FEATURES
===========================================================================

Constant Features contain the same value
for every observation.

Example

Country = India

India

India

India

These features do not help Machine Learning.
"""

print("Constant Features")

constant=[]

for col in df.columns:
    if df[col].nunique()==1:
        constant.append(col)

print(constant)

print()

"""
===========================================================================
                    LOW VARIANCE FEATURES
===========================================================================

Features with very little variation usually
contribute less information to a model.

Check variance before training.
"""

print(df.select_dtypes(include=["int64","float64"]).var())

print()

"""
===========================================================================
                    FEATURE SELECTION BASICS
===========================================================================

Useful Features

- High relationship with target
- Low redundancy
- Sufficient variance

Remove Features

- Constant Features
- Duplicate Features
- Highly Redundant Features
"""

"""
===========================================================================
                    BUSINESS INSIGHTS
===========================================================================

- Passenger Class strongly influences Fare.
- Female passengers show a higher survival rate.
- Fare generally increases for First Class passengers.
- Some features contribute more towards prediction than others.
"""

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Analyze relationships before feature selection.
- Remove constant features.
- Check variance of numerical features.
- Use multiple plots to understand relationships.
- Combine statistical analysis with visualization.
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Do not remove features without analysis.
2. High correlation alone should not decide feature removal.
3. Constant features add no predictive value.
4. Always inspect relationships visually.
5. Consider domain knowledge during feature selection.
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Pair Plot
↓
Multiple Relationships

Scatter Plot
↓
Numerical Relationship

Box Plot
↓
Category vs Numerical

Violin Plot
↓
Distribution

Constant Feature
↓
No Information

Low Variance
↓
Low Predictive Power
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Relationship Analysis?
2. Why is Pair Plot used?
3. Difference between Box Plot and Violin Plot?
4. What are Constant Features?
5. What are Redundant Features?
6. What are Low Variance Features?
7. Why is Feature Selection important?
8. Which plots are useful for comparing features?
9. Why analyze feature relationships before ML?
10. How do redundant features affect models?
"""
