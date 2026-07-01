"""
===========================================================================
                FEATURE ENGINEERING MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project

Titanic Dataset - Feature Engineering Pipeline

===========================================================================
Project Objectives

- Clean Data
- Create New Features
- Transform Features
- Encode Categorical Features
- Scale Numerical Features
- Select Important Features
- Apply PCA
- Prepare Final Dataset for Machine Learning

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    PowerTransformer
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("             FEATURE ENGINEERING MINI PROJECT")
print("="*80)
print()

print("Original Shape :", df.shape)
print()

# ==========================================================================
# Missing Values
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Cabin"] = df["Cabin"].fillna("Unknown")

# ==========================================================================
# Feature Creation
# ==========================================================================

df["Family_Size"] = df["SibSp"] + df["Parch"] + 1
df["Is_Alone"] = (df["Family_Size"] == 1).astype(int)
df["Fare_Per_Person"] = df["Fare"] / df["Family_Size"]

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,12,18,35,60,100],
    labels=["Child","Teen","Young Adult","Adult","Senior"]
)

# ==========================================================================
# Feature Transformation
# ==========================================================================

df["Fare_Log"] = np.log1p(df["Fare"])

pt = PowerTransformer(method="yeo-johnson")
df["Age_Transformed"] = pt.fit_transform(df[["Age"]])

# ==========================================================================
# Encoding
# ==========================================================================

le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])
df["Embarked"] = le.fit_transform(df["Embarked"])
df["Age_Group"] = le.fit_transform(df["Age_Group"].astype(str))

# ==========================================================================
# Feature Selection
# ==========================================================================

data = df.drop(columns=["Name","Ticket","Cabin"], errors="ignore")
data = pd.get_dummies(data, drop_first=True)

X = data.drop("Survived", axis=1)
y = data["Survived"]

selector = SelectKBest(score_func=mutual_info_classif, k=8)
X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("Selected Features")
print(selected_features.tolist())
print()

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X[selected_features])

# ==========================================================================
# PCA
# ==========================================================================

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Explained Variance :", pca.explained_variance_ratio_)
print()

# ==========================================================================
# Visualization
# ==========================================================================

plt.figure(figsize=(8,5))
sns.scatterplot(
    x=X_pca[:,0],
    y=X_pca[:,1],
    hue=y
)
plt.title("PCA Projection")
plt.tight_layout()
plt.show()

importance = pd.DataFrame({
    "Feature": selected_features,
    "Score": selector.scores_[selector.get_support()]
}).sort_values("Score", ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(data=importance, x="Score", y="Feature")
plt.title("Selected Feature Scores")
plt.tight_layout()
plt.show()

# ==========================================================================
# Final Dataset
# ==========================================================================

final_df = pd.DataFrame(X_scaled, columns=selected_features)
final_df["Survived"] = y.values

print("Final Dataset")
print(final_df.head())
print()

print("Final Shape :", final_df.shape)
print()

"""
===========================================================================
BUSINESS INSIGHTS
===========================================================================

1. Family related features improve predictive capability.
2. Log transformation reduces Fare skewness.
3. Feature Selection removes less useful variables.
4. PCA helps reduce dimensionality.
5. Proper Feature Engineering improves Machine Learning performance.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Handle missing values first.
- Create meaningful features.
- Transform skewed variables.
- Encode categorical variables.
- Scale before PCA.
- Perform Feature Selection before model training.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Avoid data leakage.
2. Fit transformers only on training data.
3. Do not remove features without analysis.
4. Encode categorical variables correctly.
5. Save preprocessing objects for inference.
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What are the steps in a Feature Engineering pipeline?
2. Why create Family_Size?
3. Why apply log transformation?
4. Why encode categorical variables?
5. Why standardize before PCA?
6. What is Mutual Information?
7. Why perform Feature Selection?
8. What is the purpose of PCA?
9. Why save preprocessing objects?
10. How does Feature Engineering improve model performance?
"""
