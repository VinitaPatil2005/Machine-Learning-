"""
===========================================================================
            DIMENSIONALITY REDUCTION BASICS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Dimensionality Reduction?
- Curse of Dimensionality
- Feature Selection vs Feature Extraction
- Principal Component Analysis (PCA)
- Explained Variance
- PCA Visualization
- Introduction to LDA
- Introduction to t-SNE

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = pd.get_dummies(df, drop_first=True)

print("=" * 80)
print("            DIMENSIONALITY REDUCTION BASICS")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS DIMENSIONALITY REDUCTION?
===========================================================================

Dimensionality Reduction is the process of reducing
the number of input features while preserving as
much useful information as possible.

Objectives

- Reduce complexity
- Faster training
- Reduce overfitting
- Improve visualization
"""

"""
===========================================================================
CURSE OF DIMENSIONALITY
===========================================================================

As the number of features increases,

- Data becomes sparse.
- Distance calculations become less meaningful.
- Model complexity increases.
- More training data is required.
"""

"""
===========================================================================
FEATURE SELECTION VS FEATURE EXTRACTION
===========================================================================

Feature Selection

↓

Select existing features.

Example

Age
Fare
Pclass

----------------------------------------

Feature Extraction

↓

Create new features.

Example

Principal Components (PC1, PC2)
"""

# ==========================================================================
# Prepare Data
# ==========================================================================

X = df.drop("Survived", axis=1)

X = X.select_dtypes(include=["int64", "float64", "bool"]).astype(float)

y = df["Survived"]

# ==========================================================================
# Standardization
# ==========================================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================================================================
# PCA
# ==========================================================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df["Survived"] = y.values

print("Explained Variance Ratio")
print(pca.explained_variance_ratio_)
print()

print("Total Explained Variance")
print(pca.explained_variance_ratio_.sum())
print()

# ==========================================================================
# PCA Scatter Plot
# ==========================================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Survived"
)

plt.title("PCA Projection")
plt.tight_layout()
plt.show()

# ==========================================================================
# Explained Variance Plot
# ==========================================================================

full_pca = PCA()

full_pca.fit(X_scaled)

plt.figure(figsize=(8,5))

plt.plot(
    range(1, len(full_pca.explained_variance_ratio_) + 1),
    full_pca.explained_variance_ratio_,
    marker="o"
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Explained Variance by Components")
plt.grid(True)

plt.tight_layout()
plt.show()

# ==========================================================================
# PCA Components
# ==========================================================================

components = pd.DataFrame(
    pca.components_,
    columns=X.columns,
    index=["PC1", "PC2"]
)

print("Principal Components")
print(components)
print()

"""
===========================================================================
INTRODUCTION TO LDA
===========================================================================

Linear Discriminant Analysis (LDA)

- Supervised Technique
- Uses class labels
- Maximizes class separation
- Used for classification problems
"""

"""
===========================================================================
INTRODUCTION TO T-SNE
===========================================================================

t-SNE

- Non-linear dimensionality reduction
- Excellent for visualization
- Commonly used for high-dimensional data
- Mostly used for exploratory analysis
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Standardize features before PCA.
- Choose components based on explained variance.
- Use PCA mainly for numerical features.
- Interpret principal components carefully.
- Validate model performance after reduction.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not apply PCA before handling missing values.
2. Standardize features before PCA.
3. PCA may reduce interpretability.
4. Do not assume PCA always improves accuracy.
5. Use PCA only when dimensionality is high.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

PCA
↓
Principal Components

LDA
↓
Supervised

t-SNE
↓
Visualization

Feature Selection
↓
Keep Existing Features

Feature Extraction
↓
Create New Features
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Dimensionality Reduction?
2. What is the Curse of Dimensionality?
3. Difference between Feature Selection and Feature Extraction?
4. What is PCA?
5. Why standardize before PCA?
6. What is Explained Variance?
7. What is LDA?
8. What is t-SNE?
9. When should PCA be used?
10. Does PCA always improve model accuracy?
"""
