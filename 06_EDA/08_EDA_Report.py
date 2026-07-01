"""
===========================================================================
                        EDA REPORT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- Dataset Overview
- Missing Value Analysis
- Duplicate Analysis
- Descriptive Statistics
- Univariate Analysis
- Bivariate Analysis
- Correlation Analysis
- Outlier Analysis
- Business Insights
- Final Report

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("="*80)
print("                 EXPLORATORY DATA ANALYSIS REPORT")
print("="*80)
print()

# ==========================================================================
# Dataset Overview
# ==========================================================================

print("Shape :", df.shape)
print("\nColumns")
print(df.columns)
print("\nData Types")
print(df.dtypes)
print("\nMissing Values")
print(df.isnull().sum())
print("\nDuplicate Records :", df.duplicated().sum())
print()

# ==========================================================================
# Statistics
# ==========================================================================

print("="*80)
print("DESCRIPTIVE STATISTICS")
print("="*80)
print(df.describe(include="all"))
print()

# ==========================================================================
# Missing Values Plot
# ==========================================================================

missing = df.isnull().sum()

plt.figure(figsize=(10,5))
missing.plot(kind="bar")
plt.title("Missing Values")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ==========================================================================
# Survival Count
# ==========================================================================

plt.figure(figsize=(6,4))
sns.countplot(data=df,x="Survived")
plt.title("Survival Count")
plt.tight_layout()
plt.show()

# ==========================================================================
# Passenger Class
# ==========================================================================

plt.figure(figsize=(6,4))
sns.countplot(data=df,x="Pclass")
plt.title("Passenger Class Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Gender Distribution
# ==========================================================================

plt.figure(figsize=(6,4))
sns.countplot(data=df,x="Sex")
plt.title("Gender Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Histogram
# ==========================================================================

plt.figure(figsize=(7,4))
sns.histplot(df["Age"],kde=True,bins=30)
plt.title("Age Distribution")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.histplot(df["Fare"],kde=True,bins=30)
plt.title("Fare Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Boxplots
# ==========================================================================

plt.figure(figsize=(7,4))
sns.boxplot(data=df,x="Pclass",y="Fare")
plt.title("Fare by Passenger Class")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.boxplot(data=df,x="Sex",y="Age")
plt.title("Age by Gender")
plt.tight_layout()
plt.show()

# ==========================================================================
# Violin Plot
# ==========================================================================

plt.figure(figsize=(7,4))
sns.violinplot(data=df,x="Pclass",y="Age")
plt.title("Age Distribution by Passenger Class")
plt.tight_layout()
plt.show()

# ==========================================================================
# Scatter Plot
# ==========================================================================

plt.figure(figsize=(7,5))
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
# Correlation
# ==========================================================================

numeric = df.select_dtypes(include=["int64","float64"])

corr = numeric.corr()

print("Correlation Matrix")
print(corr)
print()

plt.figure(figsize=(8,6))
sns.heatmap(corr,annot=True,cmap="coolwarm",fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================================
# GroupBy
# ==========================================================================

print("Average Fare by Passenger Class")
print(df.groupby("Pclass")["Fare"].mean())
print()

print("Survival Rate by Gender")
print(df.groupby("Sex")["Survived"].mean())
print()

print("Survival Rate by Passenger Class")
print(df.groupby("Pclass")["Survived"].mean())
print()

# ==========================================================================
# Business Insights
# ==========================================================================

print("="*80)
print("BUSINESS INSIGHTS")
print("="*80)

insights = [
"1. First Class passengers paid significantly higher fares.",
"2. Female passengers had a higher survival rate.",
"3. Fare distribution is highly right skewed.",
"4. Age contains a few extreme values.",
"5. Passenger Class influences survival probability.",
"6. Missing values should be handled before model training.",
"7. Correlation helps identify useful numerical features.",
"8. Outlier analysis improves data quality."
]

for i in insights:
    print(i)

print()

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Perform EDA before Feature Engineering.
- Combine statistics with visualizations.
- Investigate missing values before training.
- Use multiple plots to understand the data.
- Document insights after every analysis.

===========================================================================
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Never skip EDA before Machine Learning.
2. Do not rely on one visualization.
3. Handle missing values before interpretation.
4. Correlation does not imply causation.
5. Validate every business insight with data.

===========================================================================
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

EDA
↓
Understand Data

Statistics
↓
Describe Data

Visualization
↓
See Patterns

Correlation
↓
Relationships

Insights
↓
Decision Making

===========================================================================
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is an EDA report?
2. Why is EDA important before Machine Learning?
3. Which visualizations are commonly used in EDA?
4. Why use a heatmap?
5. Why use pair plots?
6. How do you identify outliers?
7. What business insights can EDA provide?
8. Difference between statistics and visualization?
9. Which plots are used for categorical variables?
10. What should an ideal EDA report contain?
"""
