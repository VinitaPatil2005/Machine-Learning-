"""
===========================================================================
                    CORRELATION ANALYSIS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Topics Covered

- What is Correlation?
- Pearson, Spearman and Kendall Correlation
- Correlation Matrix
- Correlation Heatmap
- Pair Plot
- Scatter Plot
- Correlation with Target
- Feature Selection
- Multicollinearity
- Variance Inflation Factor (VIF)
- Business Insights

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("                    CORRELATION ANALYSIS")
print("=" * 80)
print()

# ==========================================================================
# Data Preparation
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

numerical = df.select_dtypes(include=["int64", "float64"])

"""
===========================================================================
                    WHAT IS CORRELATION?
===========================================================================

Correlation measures the strength and direction of the relationship
between two numerical variables.

Range

+1  -> Perfect Positive Correlation
 0  -> No Correlation
-1  -> Perfect Negative Correlation

Closer to +1 or -1 means a stronger relationship.

"""

# ==========================================================================
# Pearson Correlation
# ==========================================================================

pearson = numerical.corr(method="pearson")

print("Pearson Correlation Matrix")
print(pearson)
print()

# ==========================================================================
# Spearman Correlation
# ==========================================================================

spearman = numerical.corr(method="spearman")

print("Spearman Correlation Matrix")
print(spearman)
print()

# ==========================================================================
# Kendall Correlation
# ==========================================================================

kendall = numerical.corr(method="kendall")

print("Kendall Correlation Matrix")
print(kendall)
print()

# ==========================================================================
# Heatmap
# ==========================================================================

plt.figure(figsize=(12,8))
sns.heatmap(
    pearson,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Pearson Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================================
# Pair Plot
# ==========================================================================

sns.pairplot(
    numerical[["Age","Fare","Pclass","Survived"]].dropna(),
    hue="Survived"
)
plt.show()

# ==========================================================================
# Correlation With Target
# ==========================================================================

target_corr = pearson["Survived"].sort_values(ascending=False)

print("Correlation with Target")
print(target_corr)
print()

plt.figure(figsize=(8,5))
target_corr.plot(kind="bar")
plt.title("Correlation with Target")
plt.ylabel("Correlation")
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
# Strong Correlations
# ==========================================================================

print("Strong Positive Correlation (>0.5)")
print(pearson[pearson > 0.5])

print()

print("Strong Negative Correlation (<-0.5)")
print(pearson[pearson < -0.5])

print()

# ==========================================================================
# Feature Selection
# ==========================================================================

selected = target_corr.abs().sort_values(ascending=False)

print("Feature Importance using Correlation")
print(selected)

print()

# ==========================================================================
# Multicollinearity
# ==========================================================================

print("="*80)
print("MULTICOLLINEARITY")
print("="*80)

high_corr = pearson.where(abs(pearson) > 0.80)

print(high_corr)

print()

# ==========================================================================
# Variance Inflation Factor
# ==========================================================================

features = numerical.drop(columns=["Survived"], errors="ignore").dropna()

vif = pd.DataFrame()

vif["Feature"] = features.columns

vif["VIF"] = [
    variance_inflation_factor(features.values, i)
    for i in range(features.shape[1])
]

print(vif)

print()

# ==========================================================================
# Business Insights
# ==========================================================================

print("="*80)
print("BUSINESS INSIGHTS")
print("="*80)

print("""
1. Passenger Class has a strong relationship with Fare.
2. Fare shows a positive relationship with Survival.
3. Highly correlated features should be checked before model training.
4. Correlation helps in feature selection but should not be the only criterion.
5. Correlation does not imply causation.
""")

"""
===========================================================================
                    BEST PRACTICES
===========================================================================

- Handle missing values before correlation.
- Use Pearson for linear relationships.
- Use Spearman for ranked or monotonic relationships.
- Check multicollinearity before Linear Regression.
- Use heatmaps for quick interpretation.

===========================================================================
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Correlation does not imply causation.
2. Do not calculate Pearson correlation on text columns.
3. High correlation does not always mean a feature is useful.
4. Always handle missing values before correlation analysis.
5. Remove highly correlated duplicate features carefully.

===========================================================================
"""

"""
===========================================================================
                        MEMORY TIPS
===========================================================================

Pearson
↓
Linear Relationship

Spearman
↓
Rank Correlation

Kendall
↓
Ordinal Association

Heatmap
↓
Visual Correlation

VIF
↓
Detect Multicollinearity

===========================================================================
"""

"""
===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Correlation?
2. What are Pearson, Spearman and Kendall Correlation?
3. Difference between Correlation and Covariance?
4. What is a Correlation Matrix?
5. What is a Heatmap?
6. What is Multicollinearity?
7. What is VIF?
8. Why is Correlation important for Feature Selection?
9. Does Correlation imply causation?
10. Which algorithms are affected by Multicollinearity?
"""
