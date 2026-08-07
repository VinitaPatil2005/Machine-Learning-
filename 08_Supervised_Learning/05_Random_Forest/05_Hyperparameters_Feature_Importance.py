"""
===========================================================================
     RANDOM FOREST - HYPERPARAMETERS & FEATURE IMPORTANCE
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- n_estimators
- criterion
- max_depth
- max_features
- min_samples_split
- min_samples_leaf
- bootstrap
- oob_score
- random_state
- Feature Importance
- Hyperparameter Comparison

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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
# Hyperparameter Comparison
# ==========================================================================

configs = [

    {

        "n_estimators":50,

        "max_depth":5,

        "max_features":"sqrt",

        "bootstrap":True

    },

    {

        "n_estimators":100,

        "max_depth":8,

        "max_features":"sqrt",

        "bootstrap":True

    },

    {

        "n_estimators":200,

        "max_depth":None,

        "max_features":"log2",

        "bootstrap":True

    },

    {

        "n_estimators":300,

        "max_depth":10,

        "max_features":None,

        "bootstrap":False

    }

]

results = []

for config in configs:

    model = RandomForestClassifier(

        n_estimators=config["n_estimators"],

        max_depth=config["max_depth"],

        max_features=config["max_features"],

        bootstrap=config["bootstrap"],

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

        "Trees":config["n_estimators"],

        "Max Depth":config["max_depth"],

        "Max Features":config["max_features"],

        "Bootstrap":config["bootstrap"],

        "Accuracy":round(accuracy,4)

    })

results = pd.DataFrame(results)

print("="*80)
print("      RANDOM FOREST HYPERPARAMETER COMPARISON")
print("="*80)

print()

print(results)

print()

# ==========================================================================
# Train Best Model
# ==========================================================================

model = RandomForestClassifier(

    n_estimators=200,

    max_depth=8,

    max_features="sqrt",

    bootstrap=True,

    oob_score=True,

    random_state=42

)

model.fit(

    X_train,

    y_train

)

print("Out Of Bag Score")

print(round(model.oob_score_,4))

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

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.show()

# ==========================================================================
# Accuracy Comparison
# ==========================================================================

plt.figure(figsize=(8,5))

plt.plot(

    results["Trees"],

    results["Accuracy"],

    marker="o",

    linewidth=2

)

plt.xlabel("Number of Trees")

plt.ylabel("Accuracy")

plt.title("Accuracy vs Number of Trees")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
IMPORTANT HYPERPARAMETERS
===========================================================================

n_estimators

↓

Number of Decision Trees

Recommended

100+

------------------------------------------

criterion

↓

gini

entropy

log_loss

------------------------------------------

max_depth

↓

Maximum Tree Depth

------------------------------------------

max_features

↓

Number of Features
considered for splitting

Options

sqrt

log2

None

------------------------------------------

min_samples_split

↓

Minimum samples
required to split a node

------------------------------------------

min_samples_leaf

↓

Minimum samples
required in a leaf node

------------------------------------------

bootstrap

↓

True

Bootstrap Sampling Enabled

False

Entire Dataset Used

------------------------------------------

oob_score

↓

Uses Out Of Bag Samples

for validation

without a validation dataset.
"""

"""
===========================================================================
FEATURE IMPORTANCE
===========================================================================

Random Forest calculates

Average Importance

across all Decision Trees.

Higher Importance

↓

More Influential Feature

Useful for

- Feature Selection

- Explainability

- Model Interpretation

===========================================================================
BEST PRACTICES
===========================================================================

- Use 100 or more trees.

- Enable OOB Score.

- Tune max_depth.

- Compare max_features.

- Analyze Feature Importance.

===========================================================================
ERRORS
===========================================================================

1. Using very few trees.

2. Ignoring OOB Score.

3. Ignoring Feature Importance.

4. Using unlimited depth.

5. Not tuning max_features.

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is n_estimators?

2. What is max_features?

3. What is bootstrap?

4. What is OOB Score?

5. Why use OOB instead of Validation Set?

6. What is Feature Importance?

7. Why use many trees?

8. Which hyperparameter controls tree depth?

9. Why tune max_features?

10. Which Random Forest hyperparameters are most important?
"""