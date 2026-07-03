"""
===========================================================================
                K-NEAREST NEIGHBORS - HYPERPARAMETERS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- n_neighbors
- weights
- algorithm
- leaf_size
- metric
- p
- Hyperparameter Comparison

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

X = df.drop("target", axis=1)

y = df["target"]

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ==========================================================================
# Compare Different Hyperparameters
# ==========================================================================

configs = [

    {
        "n_neighbors":3,
        "weights":"uniform",
        "metric":"minkowski",
        "algorithm":"auto"
    },

    {
        "n_neighbors":5,
        "weights":"uniform",
        "metric":"minkowski",
        "algorithm":"auto"
    },

    {
        "n_neighbors":7,
        "weights":"distance",
        "metric":"euclidean",
        "algorithm":"auto"
    },

    {
        "n_neighbors":9,
        "weights":"distance",
        "metric":"manhattan",
        "algorithm":"auto"
    }

]

results = []

for config in configs:

    model = KNeighborsClassifier(

        n_neighbors=config["n_neighbors"],
        weights=config["weights"],
        metric=config["metric"],
        algorithm=config["algorithm"]

    )

    model.fit(
        X_train,
        y_train
    )

    prediction = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    results.append({

        "K":config["n_neighbors"],
        "Weights":config["weights"],
        "Metric":config["metric"],
        "Algorithm":config["algorithm"],
        "Accuracy":round(accuracy,4)

    })

results = pd.DataFrame(results)

print("="*80)
print("              KNN HYPERPARAMETER COMPARISON")
print("="*80)

print()

print(results)

print()

# ==========================================================================
# Accuracy Visualization
# ==========================================================================

plt.figure(figsize=(8,5))

plt.bar(
    results["K"].astype(str),
    results["Accuracy"]
)

plt.xlabel("K Value")

plt.ylabel("Accuracy")

plt.title("Accuracy for Different Hyperparameters")

plt.grid(axis="y")

plt.tight_layout()

plt.show()

"""
===========================================================================
IMPORTANT HYPERPARAMETERS
===========================================================================

n_neighbors

Number of nearest neighbors.

Common Values

3

5

7

9

------------------------------------------

weights

uniform

↓

All neighbors contribute equally.

------------------------------------------

distance

↓

Closer neighbors contribute more.

------------------------------------------

algorithm

auto

ball_tree

kd_tree

brute

------------------------------------------

metric

euclidean

↓

Straight Line Distance

------------------------------------------

manhattan

↓

City Block Distance

------------------------------------------

minkowski

↓

General Distance Formula

------------------------------------------

leaf_size

Used for Ball Tree and KD Tree.

Default

30

------------------------------------------

p

p = 1

↓

Manhattan

------------------------------------------

p = 2

↓

Euclidean
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale features before training.
- Try multiple K values.
- Compare different distance metrics.
- Use Cross Validation.
- Tune hyperparameters instead of using defaults.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Choosing K randomly.
2. Ignoring feature scaling.
3. Using only Euclidean distance.
4. Not comparing different hyperparameters.
5. Evaluating only on training data.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

K

↓

Weights

↓

Metric

↓

Algorithm

↓

Prediction
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What are hyperparameters?
2. What is n_neighbors?
3. Difference between uniform and distance weights?
4. What is leaf_size?
5. Difference between Ball Tree and KD Tree?
6. What is metric?
7. What is p in Minkowski Distance?
8. Which metric is the default?
9. Why tune K?
10. Why compare multiple hyperparameters?
"""