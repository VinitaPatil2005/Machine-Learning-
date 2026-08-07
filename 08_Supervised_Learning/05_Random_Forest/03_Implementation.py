"""
===========================================================================
                RANDOM FOREST - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Build Random Forest
- Train Model
- Predictions
- Probability Prediction
- Feature Importance
- Compare n_estimators
- Visualize One Decision Tree

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("              RANDOM FOREST IMPLEMENTATION")
print("=" * 80)
print()

print("First Five Records")

print(df.head())

print()

print("Dataset Shape :", df.shape)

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

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("Training Shape :", X_train.shape)

print("Testing Shape :", X_test.shape)

print()

# ==========================================================================
# Build Random Forest
# ==========================================================================

model = RandomForestClassifier(

    n_estimators=100,

    criterion="gini",

    max_depth=5,

    random_state=42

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

predictions = model.predict(

    X_test

)

probabilities = model.predict_proba(

    X_test

)

results = pd.DataFrame({

    "Actual":y_test.values,

    "Predicted":predictions

})

print(results.head())

print()

# ==========================================================================
# Accuracy
# ==========================================================================

accuracy = accuracy_score(

    y_test,

    predictions

)

print("Accuracy :",round(accuracy,4))

print()

# ==========================================================================
# Feature Importance
# ==========================================================================

importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("Top 10 Important Features")

print()

print(importance.head(10))

print()

plt.figure(figsize=(10,6))

plt.barh(

    importance["Feature"][:10],

    importance["Importance"][:10]

)

plt.gca().invert_yaxis()

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Feature Importance")

plt.tight_layout()

plt.show()

# ==========================================================================
# Compare Different Number of Trees
# ==========================================================================

estimators = [10,50,100,200]

accuracies = []

for n in estimators:

    rf = RandomForestClassifier(

        n_estimators=n,

        random_state=42

    )

    rf.fit(

        X_train,

        y_train

    )

    pred = rf.predict(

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

    estimators,

    accuracies,

    marker="o",

    linewidth=2

)

plt.xlabel("Number of Trees")

plt.ylabel("Accuracy")

plt.title("Accuracy vs Number of Trees")

plt.grid(True)

plt.tight_layout()

plt.show()

# ==========================================================================
# Visualize One Decision Tree
# ==========================================================================

plt.figure(figsize=(18,10))

plot_tree(

    model.estimators_[0],

    feature_names=X.columns,

    class_names=["Malignant","Benign"],

    filled=True,

    rounded=True,

    fontsize=7

)

plt.title("One Decision Tree from Random Forest")

plt.show()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

prediction = model.predict(

    new_samples

)

probability = model.predict_proba(

    new_samples

)

print("Predictions")

print(prediction)

print()

print("Prediction Probabilities")

print(probability)

print()

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset

↓

Bootstrap Sampling

↓

Random Forest

↓

fit()

↓

predict()

↓

Feature Importance

↓

Prediction
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Use enough trees.

- Tune max_depth.

- Tune max_features.

- Analyze Feature Importance.

- Enable OOB Score whenever possible.

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. How do you implement Random Forest?

2. What is n_estimators?

3. Why use many trees?

4. What is Feature Importance?

5. Why visualize one tree?

6. Can Random Forest predict probabilities?

7. What happens if n_estimators increases?

8. Why does Random Forest reduce overfitting?

9. Why is Random Forest more accurate?

10. Which parameter controls the number of trees?
"""