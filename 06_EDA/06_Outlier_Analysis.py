"""
===========================================================================
                        OUTLIER ANALYSIS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What are Outliers?
- Why Outlier Analysis?
- Detecting Outliers
- IQR Method
- Z-Score Method
- Box Plot
- Histogram
- KDE Plot
- Scatter Plot
- Removing Outliers
- Capping Outliers
- Business Insights

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import zscore

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())

print("="*80)
print("                       OUTLIER ANALYSIS")
print("="*80)
print()

"""
===========================================================================
                        WHAT ARE OUTLIERS?
===========================================================================

Outliers are observations that are significantly
different from the majority of the data.

They may be caused by

- Data Entry Errors
- Measurement Errors
- Rare Events
- Genuine Extreme Values

Outliers can affect many Machine Learning algorithms.
"""

# ==========================================================================
# Numerical Columns
# ==========================================================================

num = df[["Age","Fare"]]

print(num.describe())
print()

# ==========================================================================
# Histogram
# ==========================================================================

plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Age Histogram
# ==========================================================================

plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Boxplots
# ==========================================================================

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Box Plot")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Age"])
plt.title("Age Box Plot")
plt.tight_layout()
plt.show()

# ==========================================================================
# KDE Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.kdeplot(df["Fare"], fill=True)
plt.title("Fare KDE Plot")
plt.tight_layout()
plt.show()

# ==========================================================================
# Scatter Plot
# ==========================================================================

plt.figure(figsize=(8,5))
sns.scatterplot(data=df,x="Age",y="Fare",hue="Survived")
plt.title("Age vs Fare")
plt.tight_layout()
plt.show()

"""
===========================================================================
                    IQR METHOD
===========================================================================
"""

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

print("Q1 :",Q1)
print("Q3 :",Q3)
print("IQR :",IQR)
print("Lower Limit :",lower)
print("Upper Limit :",upper)
print()

outliers = df[(df["Fare"] < lower) | (df["Fare"] > upper)]

print("Number of Outliers :",len(outliers))
print()

print(outliers[["Fare"]].head())
print()

# ==========================================================================
# Remove Outliers
# ==========================================================================

clean_df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

print("Original Shape :",df.shape)
print("After Removing Outliers :",clean_df.shape)
print()

# ==========================================================================
# Z Score
# ==========================================================================

df["Fare_Z"] = zscore(df["Fare"])

z_outliers = df[np.abs(df["Fare_Z"]) > 3]

print("Outliers using Z Score")

print(z_outliers[["Fare","Fare_Z"]].head())

print()

# ==========================================================================
# Capping
# ==========================================================================

capped = df.copy()

capped["Fare"] = np.where(

    capped["Fare"] > upper,

    upper,

    capped["Fare"]

)

print("Maximum Fare Before :",df["Fare"].max())
print("Maximum Fare After :",capped["Fare"].max())
print()

# ==========================================================================
# Compare Before and After
# ==========================================================================

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
sns.boxplot(x=df["Fare"])
plt.title("Before")

plt.subplot(1,2,2)
sns.boxplot(x=capped["Fare"])
plt.title("After Capping")

plt.tight_layout()
plt.show()

"""
===========================================================================
                    BUSINESS INSIGHTS
===========================================================================

- Most passengers paid relatively low fares.
- A few passengers paid extremely high fares.
- These extreme values influence the mean.
- RobustScaler is more suitable when many outliers exist.
- Decision Trees are less sensitive to outliers than Linear Regression.
"""

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Always visualize the data before removing outliers.
- Investigate the reason for extreme values.
- Use IQR for skewed data.
- Use Z-Score for approximately normal distributions.
- Consider capping instead of deleting observations.
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Never remove outliers without understanding the dataset.
2. Genuine outliers may contain important information.
3. Use IQR instead of Z-Score for skewed distributions.
4. Always compare distributions before and after removing outliers.
5. Outlier handling depends on the Machine Learning algorithm.
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Outlier
↓
Extreme Observation

IQR
↓
Q3 - Q1

Z Score
↓
|Z| > 3

Box Plot
↓
Detect Outliers

Capping
↓
Replace Extreme Values
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is an outlier?
2. Why are outliers important?
3. What is the IQR method?
4. What is the Z-Score method?
5. Difference between IQR and Z-Score?
6. What is capping?
7. Which algorithms are affected by outliers?
8. Should all outliers be removed?
9. Which visualization is best for detecting outliers?
10. When should RobustScaler be preferred?
"""
