"""
===========================================================================
                BINNING AND DISCRETIZATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Binning?
- Why Binning?
- Equal Width Binning
- Equal Frequency Binning
- Manual Binning
- pd.cut()
- pd.qcut()
- Advantages and Disadvantages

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

print("="*80)
print("              BINNING AND DISCRETIZATION")
print("="*80)
print()

"""
===========================================================================
WHAT IS BINNING?
===========================================================================

Binning converts continuous numerical values into
discrete intervals (bins).

Example

Age

5
18
27
45
70

↓

Child
Teen
Adult
Senior
"""

print("Original Age")
print(df["Age"].head())
print()

# ==========================================================================
# Equal Width Binning
# ==========================================================================

df["Age_Equal_Width"] = pd.cut(
    df["Age"],
    bins=5
)

print(df[["Age","Age_Equal_Width"]].head())
print()

# ==========================================================================
# Manual Binning
# ==========================================================================

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,12,18,35,60,100],
    labels=[
        "Child",
        "Teen",
        "Young Adult",
        "Adult",
        "Senior"
    ]
)

print(df[["Age","Age_Group"]].head())
print()

# ==========================================================================
# Equal Frequency Binning
# ==========================================================================

df["Fare_Quartiles"] = pd.qcut(
    df["Fare"],
    q=4,
    labels=[
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)

print(df[["Fare","Fare_Quartiles"]].head())
print()

# ==========================================================================
# Frequency
# ==========================================================================

print("Age Groups")
print(df["Age_Group"].value_counts())
print()

print("Fare Quartiles")
print(df["Fare_Quartiles"].value_counts())
print()

# ==========================================================================
# Visualizations
# ==========================================================================

plt.figure(figsize=(7,4))
sns.countplot(data=df,x="Age_Group")
plt.title("Manual Age Groups")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.countplot(data=df,x="Fare_Quartiles")
plt.title("Equal Frequency Bins")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df["Age"],bins=30,kde=True)
plt.title("Original Age Distribution")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="Age_Group",y="Fare")
plt.title("Fare by Age Group")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

"""
===========================================================================
ADVANTAGES
===========================================================================

- Reduces effect of noise.
- Simplifies continuous data.
- Improves interpretability.
- Useful for some ML algorithms.
"""

"""
===========================================================================
DISADVANTAGES
===========================================================================

- Information loss.
- Choice of bins affects results.
- Too many bins increase complexity.
- Too few bins lose detail.
"""

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

Salary
↓

Low
Medium
High

------------------------------------------

Temperature
↓

Cold
Warm
Hot

------------------------------------------

Age
↓

Child
Adult
Senior

------------------------------------------

Exam Marks
↓

Fail
Pass
Distinction
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Choose bins based on domain knowledge.
- Compare multiple binning methods.
- Avoid too many bins.
- Validate impact on model performance.
- Visualize bins before training.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not create too many bins.
2. Avoid arbitrary bin boundaries.
3. Check class balance after binning.
4. Validate engineered bins.
5. Use qcut when equal frequencies are required.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

pd.cut()
↓
Equal Width

pd.qcut()
↓
Equal Frequency

Manual Binning
↓
Domain Knowledge

Discretization
↓
Continuous → Categories
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Binning?
2. Why is Binning used?
3. Difference between pd.cut() and pd.qcut()?
4. What is Equal Width Binning?
5. What is Equal Frequency Binning?
6. What are the advantages of Binning?
7. What are the disadvantages of Binning?
8. When should manual binning be used?
9. Can binning improve model performance?
10. Give real-world examples of discretization.
"""
