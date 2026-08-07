"""
===========================================================================
                DECISION TREE - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Build Decision Tree Model
- Train Model
- Predict Classes
- Predict Probabilities
- Tree Visualization
- Feature Importance
- Export Tree

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)
from sklearn.metrics import accuracy_score

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("               DECISION TREE IMPLEMENTATION")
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
# Build Decision Tree
# ==========================================================================

model = DecisionTreeClassifier(

    criterion="gini",

    max_depth=4,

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

    "Actual": y_test.values,

    "Predicted": predictions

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

print("Accuracy :", round(accuracy,4))

print()

# ==========================================================================
# Feature Importance
# ==========================================================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("Top 10 Important Features")

print()

print(importance.head(10))

print()

# ==========================================================================
# Feature Importance Plot
# ==========================================================================

plt.figure(figsize=(10,6))

plt.barh(

    importance["Feature"][:10],

    importance["Importance"][:10]

)

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Top 10 Feature Importances")

plt.tight_layout()

plt.show()

# ==========================================================================
# Decision Tree Visualization
# ==========================================================================

plt.figure(figsize=(18,10))

plot_tree(

    model,

    feature_names=X.columns,

    class_names=["Malignant","Benign"],

    filled=True,

    rounded=True,

    fontsize=8

)

plt.title("Decision Tree")

plt.show()

# ==========================================================================
# Export Tree as Text
# ==========================================================================

tree_rules = export_text(

    model,

    feature_names=list(X.columns)

)

print("="*80)

print("DECISION TREE RULES")

print("="*80)

print(tree_rules)

print()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

new_predictions = model.predict(

    new_samples

)

new_probabilities = model.predict_proba(

    new_samples

)

print("Predictions")

print(new_predictions)

print()

print("Prediction Probabilities")

print(new_probabilities)

print()

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset
↓
Train Test Split
↓
DecisionTreeClassifier()
↓
fit()
↓
predict()
↓
predict_proba()
↓
Feature Importance
↓
Tree Visualization

===========================================================================
BEST PRACTICES
===========================================================================

- Tune max_depth.
- Compare Gini and Entropy.
- Analyze Feature Importance.
- Avoid overfitting.
- Evaluate on unseen data.

===========================================================================
ERRORS
===========================================================================

1. Growing a very deep tree.
2. Ignoring pruning.
3. Ignoring Feature Importance.
4. Evaluating only on training data.
5. Not tuning max_depth.

===========================================================================
MEMORY TIPS
===========================================================================

DecisionTreeClassifier()
↓
fit()
↓
predict()
↓
predict_proba()
↓
Feature Importance
↓
Tree Plot

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. How do you implement a Decision Tree?
2. What does criterion='gini' mean?
3. What is max_depth?
4. Why use random_state?
5. How do you visualize a Decision Tree?
6. What is Feature Importance?
7. Why export tree rules?
8. What happens if max_depth is very large?
9. Can Decision Trees predict probabilities?
10. Which features were most important?
"""