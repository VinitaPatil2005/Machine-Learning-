"""
===========================================================================
            LOGISTIC REGRESSION - HYPERPARAMETERS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Topics Covered

- penalty
- C
- solver
- max_iter
- class_weight
- random_state
- Hyperparameter Comparison

===========================================================================
"""

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)
df = data.frame

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================================================
# Hyperparameter Comparison
# ==========================================================================

configs = [
    {"penalty":"l2","C":0.1,"solver":"lbfgs","max_iter":1000},
    {"penalty":"l2","C":1.0,"solver":"lbfgs","max_iter":1000},
    {"penalty":"l2","C":10.0,"solver":"lbfgs","max_iter":1000},
]

results = []

for cfg in configs:

    model = LogisticRegression(
        penalty=cfg["penalty"],
        C=cfg["C"],
        solver=cfg["solver"],
        max_iter=cfg["max_iter"],
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    results.append({
        "Penalty": cfg["penalty"],
        "C": cfg["C"],
        "Solver": cfg["solver"],
        "Max Iter": cfg["max_iter"],
        "Accuracy": accuracy_score(y_test, pred)
    })

results = pd.DataFrame(results)

print("=" * 80)
print("          LOGISTIC REGRESSION HYPERPARAMETERS")
print("=" * 80)
print()

print(results)
print()

"""
===========================================================================
IMPORTANT HYPERPARAMETERS
===========================================================================

penalty

- l1
- l2
- elasticnet
- None

------------------------------------------

C

Inverse of Regularization Strength

Small C

↓

More Regularization

Large C

↓

Less Regularization

------------------------------------------

solver

Common Solvers

- lbfgs
- liblinear
- saga
- sag
- newton-cg

------------------------------------------

max_iter

Maximum iterations for optimization.

Increase if convergence warning appears.

------------------------------------------

class_weight

None

Balanced

Used for imbalanced datasets.

------------------------------------------

random_state

Controls reproducibility.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale numerical features.
- Tune C using cross-validation.
- Use class_weight='balanced' for imbalanced data.
- Increase max_iter if needed.
- Choose solver compatible with penalty.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Ignoring convergence warnings.
2. Choosing incompatible solver and penalty.
3. Using default parameters without tuning.
4. Ignoring class imbalance.
5. Comparing models on training data only.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Penalty
↓

C
↓

Solver
↓

max_iter
↓

class_weight
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is C in Logistic Regression?
2. What is penalty?
3. Difference between L1 and L2?
4. What is solver?
5. Why use max_iter?
6. What is class_weight?
7. Why set random_state?
8. When should C be small?
9. Which solver supports L1?
10. Why tune hyperparameters?
"""
