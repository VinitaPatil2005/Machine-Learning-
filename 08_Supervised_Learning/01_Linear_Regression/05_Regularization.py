"""
===========================================================================
                    REGULARIZATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Regularization?
- Overfitting
- Underfitting
- Bias Variance Tradeoff
- Ridge Regression
- Lasso Regression
- ElasticNet
- Model Comparison
- Hyperparameters

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("../datasets/Salary_Data.csv")

X = df[["YearsExperience"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=" * 80)
print("                    REGULARIZATION")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS REGULARIZATION?
===========================================================================

Regularization reduces model complexity by adding a
penalty to large coefficients.

Objectives

- Reduce Overfitting
- Improve Generalization
- Better Performance on Unseen Data
"""

"""
===========================================================================
OVERFITTING
===========================================================================

Model memorizes training data.

Training Accuracy
↓

Very High

Testing Accuracy
↓

Low
"""

"""
===========================================================================
UNDERFITTING
===========================================================================

Model is too simple.

Training Accuracy
↓

Low

Testing Accuracy
↓

Low
"""

"""
===========================================================================
BIAS VARIANCE TRADEOFF
===========================================================================

High Bias
↓

Underfitting

------------------------------------------

High Variance
↓

Overfitting

Goal

↓

Balanced Model
"""

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1000.0),
    "ElasticNet": ElasticNet(alpha=1000.0, l1_ratio=0.5)
}

comparison = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    comparison.append({
        "Model": name,
        "Coefficient": float(model.coef_[0]),
        "Intercept": float(model.intercept_),
        "R2": r2_score(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred))
    })

comparison_df = pd.DataFrame(comparison)

print("Model Comparison")
print(comparison_df)
print()

plt.figure(figsize=(8,5))
plt.bar(comparison_df["Model"], comparison_df["R2"])
plt.title("R² Score Comparison")
plt.ylabel("R² Score")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.bar(comparison_df["Model"], comparison_df["RMSE"])
plt.title("RMSE Comparison")
plt.ylabel("RMSE")
plt.tight_layout()
plt.show()

print("Hyperparameters")
print()
print("Ridge      : alpha")
print("Lasso      : alpha")
print("ElasticNet : alpha, l1_ratio")
print()

"""
===========================================================================
WHEN TO USE?
===========================================================================

Linear Regression

- Simple Linear Relationship

------------------------------------------

Ridge

- Many Correlated Features

------------------------------------------

Lasso

- Automatic Feature Selection

------------------------------------------

ElasticNet

- Combination of Ridge and Lasso
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale features before regularization.
- Tune alpha using cross-validation.
- Compare multiple models.
- Evaluate on unseen data.
- Use ElasticNet when both L1 and L2 are beneficial.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Choosing alpha without tuning.
2. Ignoring feature scaling.
3. Assuming regularization always improves accuracy.
4. Evaluating only on training data.
5. Ignoring bias-variance tradeoff.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Ridge
↓
L2 Penalty

Lasso
↓
L1 Penalty

ElasticNet
↓
L1 + L2

Regularization
↓
Reduce Overfitting
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Regularization?
2. Why is Regularization used?
3. Difference between Ridge and Lasso?
4. What is ElasticNet?
5. What is alpha?
6. What is the Bias-Variance Tradeoff?
7. What is Overfitting?
8. What is Underfitting?
9. Which algorithm performs feature selection?
10. Why scale features before Regularization?
"""
