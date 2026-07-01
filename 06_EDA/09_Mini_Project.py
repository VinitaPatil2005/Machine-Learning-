"""
===========================================================================
                    EDA MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project

Titanic Dataset - Exploratory Data Analysis

===========================================================================

Project Objectives

- Understand the Dataset
- Clean Missing Values
- Perform Univariate Analysis
- Perform Bivariate Analysis
- Perform Multivariate Analysis
- Analyze Correlations
- Detect Outliers
- Generate Business Insights

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("             TITANIC DATASET EDA MINI PROJECT")
print("="*80)
print()

# ==========================================================================
# Basic Information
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
# Data Cleaning
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")

print("Missing Values After Cleaning")
print(df.isnull().sum())
print()

# ==========================================================================
# Descriptive Statistics
# ==========================================================================

print(df.describe(include="all"))
print()

# ==========================================================================
# Count Plots
# ==========================================================================

plots = [
    ("Survived", "Survival Distribution"),
    ("Pclass", "Passenger Class"),
    ("Sex", "Gender Distribution"),
    ("Embarked", "Embarkation Port")
]

for col, title in plots:
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x=col)
    plt.title(title)
    plt.tight_layout()
    plt.show()

# ==========================================================================
# Histograms
# ==========================================================================

for col in ["Age","Fare"]:
    plt.figure(figsize=(7,4))
    sns.histplot(df[col], bins=30, kde=True)
    plt.title(f"{col} Distribution")
    plt.tight_layout()
    plt.show()

# ==========================================================================
# Box Plots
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

plt.figure(figsize=(8,5))
sns.scatterplot(
    data=df,
    x="Age",
    y="Fare",
    hue="Survived"
)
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
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================================
# GroupBy Analysis
# ==========================================================================

print("="*80)
print("GROUPBY ANALYSIS")
print("="*80)

print("\nAverage Fare by Passenger Class")
print(df.groupby("Pclass")["Fare"].mean())

print("\nAverage Age by Gender")
print(df.groupby("Sex")["Age"].mean())

print("\nSurvival Rate by Passenger Class")
print(df.groupby("Pclass")["Survived"].mean())

print("\nSurvival Rate by Gender")
print(df.groupby("Sex")["Survived"].mean())

print("\nAverage Fare by Embarked")
print(df.groupby("Embarked")["Fare"].mean())

# ==========================================================================
# Pivot Table
# ==========================================================================

print("\nPivot Table")

pivot = pd.pivot_table(
    df,
    values="Fare",
    index="Pclass",
    columns="Sex",
    aggfunc="mean"
)

print(pivot)

# ==========================================================================
# Crosstab
# ==========================================================================

print("\nCrosstab")

cross = pd.crosstab(
    df["Sex"],
    df["Survived"]
)

print(cross)

# ==========================================================================
# Business Insights
# ==========================================================================

print()
print("="*80)
print("BUSINESS INSIGHTS")
print("="*80)

insights = [
"Female passengers survived more frequently than male passengers.",
"First Class passengers had the highest survival probability.",
"Fare distribution is highly right-skewed.",
"Passenger Class strongly influences Fare.",
"Age has some extreme observations but most passengers were adults.",
"Most passengers embarked from Southampton.",
"Correlation analysis helps identify useful numerical features.",
"Missing values should always be handled before Machine Learning.",
"Visualizations make hidden patterns easier to identify.",
"EDA improves feature selection and model performance."
]

for i, insight in enumerate(insights, start=1):
    print(f"{i}. {insight}")

print()

"""
===========================================================================
                    PROJECT CONCLUSION
===========================================================================

This project demonstrates a complete Exploratory Data Analysis
workflow using the Titanic dataset.

The analysis includes

- Data Inspection
- Data Cleaning
- Statistical Analysis
- Visualization
- Correlation Analysis
- GroupBy Analysis
- Business Insights

This workflow should always be completed before
Feature Engineering and Machine Learning.

===========================================================================
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Never train a model without EDA.
2. Do not ignore missing values.
3. Correlation does not imply causation.
4. Always verify insights with data.
5. Visualizations should support statistical findings.

===========================================================================
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What are the main objectives of EDA?
2. Which visualizations are most useful during EDA?
3. Why perform correlation analysis?
4. How do you identify outliers?
5. Why are business insights important?
6. Difference between GroupBy and Pivot Table?
7. Why use Crosstab?
8. What is the importance of Pair Plot?
9. What are the steps in an EDA workflow?
10. Why is EDA performed before Machine Learning?
"""
