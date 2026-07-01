"""
===========================================================================
                    FEATURE SELECTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Feature Selection?
- Why Feature Selection?
- Filter Methods
- Wrapper Methods
- Embedded Methods
- Variance Threshold
- Correlation Based Selection
- Chi-Square Test
- Mutual Information
- Recursive Feature Elimination (RFE)
- Feature Importance

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    chi2,
    mutual_info_classif,
    RFE
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = pd.get_dummies(df, drop_first=True)

print("=" * 80)
print("                    FEATURE SELECTION")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS FEATURE SELECTION?
===========================================================================

Feature Selection is the process of selecting the
most useful features and removing irrelevant,
redundant or noisy features.

Benefits

- Faster Training
- Better Accuracy
- Reduced Overfitting
- Better Interpretability
"""

# ==========================================================================
# Split Features and Target
# ==========================================================================

X = df.drop("Survived", axis=1)
y = df["Survived"]

# Keep only numeric columns
X = X.select_dtypes(include=["int64", "float64", "bool"]).astype(float)

print("Feature Shape :", X.shape)
print()

# ==========================================================================
# Variance Threshold
# ==========================================================================

selector = VarianceThreshold(threshold=0.01)

X_var = selector.fit_transform(X)

selected_variance = X.columns[selector.get_support()]

print("Variance Threshold Features")
print(selected_variance.tolist())
print()

# ==========================================================================
# Correlation with Target
# ==========================================================================

corr = pd.concat([X, y], axis=1).corr()

target_corr = corr["Survived"].drop("Survived").sort_values(
    key=abs,
    ascending=False
)

print("Correlation with Target")
print(target_corr)
print()

plt.figure(figsize=(8,6))
target_corr.plot(kind="bar")
plt.title("Feature Correlation with Target")
plt.tight_layout()
plt.show()

# ==========================================================================
# Chi-Square Test
# ==========================================================================

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

chi = SelectKBest(score_func=chi2, k=5)

chi.fit(X_scaled, y)

chi_scores = pd.DataFrame({
    "Feature": X.columns,
    "Chi_Square": chi.scores_
}).sort_values("Chi_Square", ascending=False)

print("Chi-Square Scores")
print(chi_scores)
print()

# ==========================================================================
# Mutual Information
# ==========================================================================

mi = SelectKBest(score_func=mutual_info_classif, k=5)

mi.fit(X, y)

mi_scores = pd.DataFrame({
    "Feature": X.columns,
    "Mutual_Information": mi.scores_
}).sort_values("Mutual_Information", ascending=False)

print("Mutual Information")
print(mi_scores)
print()

# ==========================================================================
# Recursive Feature Elimination
# ==========================================================================

model = DecisionTreeClassifier(random_state=42)

rfe = RFE(model, n_features_to_select=5)

rfe.fit(X, y)

selected_rfe = X.columns[rfe.support_]

print("RFE Selected Features")
print(selected_rfe.tolist())
print()

# ==========================================================================
# Feature Importance
# ==========================================================================

model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("Decision Tree Feature Importance")
print(importance)
print()

plt.figure(figsize=(8,6))
sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Important Features")
plt.tight_layout()
plt.show()

"""
===========================================================================
FILTER METHODS
===========================================================================

- Variance Threshold
- Correlation
- Chi-Square
- Mutual Information
"""

"""
===========================================================================
WRAPPER METHODS
===========================================================================

- Forward Selection
- Backward Elimination
- Recursive Feature Elimination
"""

"""
===========================================================================
EMBEDDED METHODS
===========================================================================

- Lasso Regression
- Decision Trees
- Random Forest
- XGBoost
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Remove constant features.
- Remove highly correlated features.
- Compare multiple selection methods.
- Validate using model performance.
- Perform feature selection after preprocessing.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not remove features without analysis.
2. Different algorithms may require different features.
3. Avoid feature selection before preprocessing.
4. Correlation alone is not sufficient.
5. Validate selected features using cross-validation.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Filter
↓
Statistics

Wrapper
↓
Model Search

Embedded
↓
Model Learns

RFE
↓
Recursive Removal

Importance
↓
Tree Based Ranking
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Feature Selection?
2. Why is Feature Selection important?
3. Difference between Filter, Wrapper and Embedded methods?
4. What is Variance Threshold?
5. What is the Chi-Square Test?
6. What is Mutual Information?
7. What is Recursive Feature Elimination?
8. What is Feature Importance?
9. Which models provide feature importance?
10. When should Feature Selection be performed?
"""
