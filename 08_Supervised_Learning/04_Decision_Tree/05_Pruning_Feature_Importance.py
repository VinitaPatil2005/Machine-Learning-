"""
===========================================================================
          DECISION TREE - PRUNING & FEATURE IMPORTANCE
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Overfitting
- Underfitting
- Pre-Pruning
- Post-Pruning
- max_depth
- min_samples_split
- min_samples_leaf
- ccp_alpha
- Feature Importance
- Hyperparameter Comparison

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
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

    test_size=0.20,

    random_state=42,

    stratify=y

)

# ==========================================================================
# Compare Different Hyperparameters
# ==========================================================================

configs = [

    {

        "max_depth":3,

        "min_samples_split":2,

        "min_samples_leaf":1,

        "ccp_alpha":0.0

    },

    {

        "max_depth":5,

        "min_samples_split":4,

        "min_samples_leaf":2,

        "ccp_alpha":0.001

    },

    {

        "max_depth":7,

        "min_samples_split":6,

        "min_samples_leaf":3,

        "ccp_alpha":0.005

    },

    {

        "max_depth":None,

        "min_samples_split":2,

        "min_samples_leaf":1,

        "ccp_alpha":0.0

    }

]

results = []

for config in configs:

    model = DecisionTreeClassifier(

        criterion="gini",

        max_depth=config["max_depth"],

        min_samples_split=config["min_samples_split"],

        min_samples_leaf=config["min_samples_leaf"],

        ccp_alpha=config["ccp_alpha"],

        random_state=42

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

        "Max Depth":config["max_depth"],

        "Min Split":config["min_samples_split"],

        "Min Leaf":config["min_samples_leaf"],

        "Alpha":config["ccp_alpha"],

        "Accuracy":round(accuracy,4)

    })

results = pd.DataFrame(results)

print("="*80)
print("          DECISION TREE HYPERPARAMETER COMPARISON")
print("="*80)

print()

print(results)

print()

# ==========================================================================
# Train Best Model
# ==========================================================================

model = DecisionTreeClassifier(

    criterion="gini",

    max_depth=5,

    min_samples_split=4,

    min_samples_leaf=2,

    random_state=42

)

model.fit(

    X_train,

    y_train

)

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

# ==========================================================================
# Feature Importance Plot
# ==========================================================================

plt.figure(figsize=(10,6))

plt.barh(

    importance["Feature"][:10],

    importance["Importance"][:10]

)

plt.gca().invert_yaxis()

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Top 10 Feature Importances")

plt.tight_layout()

plt.show()

# ==========================================================================
# Accuracy Comparison
# ==========================================================================

plt.figure(figsize=(8,5))

plt.plot(

    results.index,

    results["Accuracy"],

    marker="o",

    linewidth=2

)

plt.xticks(

    results.index,

    ["Model 1","Model 2","Model 3","Model 4"]

)

plt.ylabel("Accuracy")

plt.xlabel("Models")

plt.title("Hyperparameter Comparison")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
OVERFITTING
===========================================================================

Very Deep Tree

↓

Memorizes Training Data

↓

High Training Accuracy

↓

Low Testing Accuracy

Solution

- Pruning

- max_depth

- min_samples_leaf

- ccp_alpha
"""

"""
===========================================================================
UNDERFITTING
===========================================================================

Very Small Tree

↓

Cannot Learn Patterns

↓

Low Training Accuracy

↓

Low Testing Accuracy

===========================================================================
PRE-PRUNING
===========================================================================

Stop Tree Growth Early

Methods

- max_depth
- min_samples_split
- min_samples_leaf

Advantages
- Faster
- Prevents Overfitting

===========================================================================
POST-PRUNING
===========================================================================

Grow Complete Tree
↓
Remove Unnecessary Branches

Scikit-Learn
↓
ccp_alpha

===========================================================================
IMPORTANT PARAMETERS
===========================================================================

criterion
↓
gini

entropy

------------------------------------------

max_depth
↓
Maximum Tree Depth

------------------------------------------

min_samples_split
↓
Minimum samples required
to split a node

------------------------------------------

min_samples_leaf
↓
Minimum samples in a leaf

------------------------------------------

ccp_alpha
↓
Cost Complexity Pruning

===========================================================================
BEST PRACTICES
===========================================================================

- Tune max_depth.
- Tune min_samples_leaf.
- Use Cost Complexity Pruning.
- Compare multiple models.
- Analyze Feature Importance.

===========================================================================
ERRORS
===========================================================================

1. Allowing unlimited tree depth.
2. Ignoring pruning.
3. Ignoring Feature Importance.
4. Choosing parameters randomly.
5. Evaluating only on training data.

===========================================================================
MEMORY TIPS
===========================================================================

Overfitting
↓
Pruning
↓
Feature Importance
↓
Better Generalization

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Pruning?
2. Difference between Pre-Pruning and Post-Pruning?
3. What is max_depth?
4. What is min_samples_split?
5. What is min_samples_leaf?
6. What is ccp_alpha?
7. Why does Decision Tree overfit?
8. What is Feature Importance?
9. How can overfitting be prevented?
10. Which parameter is used for Cost Complexity Pruning?
"""