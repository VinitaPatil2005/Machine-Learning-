"""
===========================================================================
                K-NEAREST NEIGHBORS - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Feature Scaling
- Build KNN Model
- Train Model
- Predict Classes
- Predict Probabilities
- Compare Different K Values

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

print("=" * 80)
print("                 KNN IMPLEMENTATION")
print("=" * 80)
print()

print(df.head())
print()

# ==========================================================================
# Features and Target
# ==========================================================================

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

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)
print()

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("Feature Scaling Completed")
print()

# ==========================================================================
# Build Model
# ==========================================================================

model = KNeighborsClassifier(
    n_neighbors=5
)

# ==========================================================================
# Train Model
# ==========================================================================

model.fit(
    X_train,
    y_train
)

print("Model Trained Successfully")
print()

# ==========================================================================
# Predictions
# ==========================================================================

predictions = model.predict(X_test)

results = pd.DataFrame({

    "Actual": y_test.values,
    "Predicted": predictions

})

print(results.head())

print()

# ==========================================================================
# Prediction Probabilities
# ==========================================================================

probabilities = model.predict_proba(X_test)

print("Prediction Probabilities")

print(probabilities[:5])

print()

# ==========================================================================
# Model Accuracy
# ==========================================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy :", round(accuracy,4))

print()

# ==========================================================================
# Compare Different K Values
# ==========================================================================

k_values = range(1,16)

accuracies = []

for k in k_values:

    knn = KNeighborsClassifier(
        n_neighbors=k
    )

    knn.fit(
        X_train,
        y_train
    )

    pred = knn.predict(
        X_test
    )

    accuracies.append(
        accuracy_score(
            y_test,
            pred
        )
    )

plt.figure(figsize=(8,5))

plt.plot(
    k_values,
    accuracies,
    marker="o"
)

plt.xlabel("K Value")

plt.ylabel("Accuracy")

plt.title("Choosing Best K")

plt.grid(True)

plt.tight_layout()

plt.show()

best_k = k_values[
    accuracies.index(max(accuracies))
]

print("Best K :", best_k)

print("Best Accuracy :", round(max(accuracies),4))

print()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:3]

new_scaled = scaler.transform(
    new_samples
)

new_prediction = model.predict(
    new_scaled
)

new_probability = model.predict_proba(
    new_scaled
)

print("Predictions")

print(new_prediction)

print()

print("Prediction Probabilities")

print(new_probability)

print()

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset

↓

Train Test Split

↓

Feature Scaling

↓

KNeighborsClassifier()

↓

fit()

↓

predict()

↓

predict_proba()

↓

Evaluation
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Always scale features.
- Choose K using validation.
- Compare multiple K values.
- Remove irrelevant features.
- Evaluate on test data.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Ignoring feature scaling.
2. Using default K without validation.
3. Training on the complete dataset.
4. Ignoring probability predictions.
5. Using too many features.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Load Dataset

↓

Scaling

↓

KNN

↓

fit()

↓

predict()

↓

Accuracy
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. How do you implement KNN?
2. Why is scaling important?
3. What does predict() return?
4. What does predict_proba() return?
5. How do you choose K?
6. What happens if K is very small?
7. What happens if K is very large?
8. Why compare multiple K values?
9. Which dataset is used?
10. Can KNN predict probabilities?
"""