"""
===========================================================================
                        IMBALANCED DATA
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

pip install imbalanced-learn

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.utils import resample

from imblearn.over_sampling import SMOTE

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("                     IMBALANCED DATA")
print("=" * 80)

print()

"""
===========================================================================
                    WHAT IS IMBALANCED DATA?
===========================================================================

Imbalanced Data means one class has significantly
more samples than another class.

Example

Spam Detection

Spam 100
Not Spam 900

The dataset is imbalanced because one class dominates the other.
"""

"""
===========================================================================
                    WHY IS IT A PROBLEM?
===========================================================================

Machine Learning models become biased towards the majority class.

Example

1000 Records

950 No Disease

50 Disease

A model predicting "No Disease"
for every patient will still achieve
95% Accuracy,
but it completely fails to identify patients with the disease.
"""

"""
===========================================================================
                    CHECK CLASS DISTRIBUTION
===========================================================================
"""

print("Class Distribution")

print(df["Survived"].value_counts())

print()

print("Percentage Distribution")

print(df["Survived"].value_counts(normalize=True) * 100)

print()

"""
===========================================================================
                    FEATURES AND TARGET
===========================================================================
"""

df["Age"] = df["Age"].fillna(df["Age"].median())

df = pd.get_dummies(

    df,

    columns=["Sex"],

    drop_first=True

)

X = df[

    [

        "Pclass",

        "Age",

        "Fare",

        "Sex_male"

    ]

]

y = df["Survived"]

"""
===========================================================================
                    TRAIN TEST SPLIT
===========================================================================
"""

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("Training Distribution")

print(y_train.value_counts())

print()

"""
===========================================================================
                    RANDOM OVERSAMPLING
===========================================================================

Duplicate minority class samples until both classes become balanced.
"""

train = X_train.copy()

train["Target"] = y_train

majority = train[train["Target"] == 0]

minority = train[train["Target"] == 1]

minority_upsampled = resample(

    minority,

    replace=True,

    n_samples=len(majority),

    random_state=42

)

oversampled = pd.concat([majority, minority_upsampled])

print("Random Oversampling")

print(oversampled["Target"].value_counts())

print()

"""
===========================================================================
                    RANDOM UNDERSAMPLING
===========================================================================

Reduce majority class samples.
"""

majority_downsampled = resample(

    majority,

    replace=False,

    n_samples=len(minority),

    random_state=42

)

undersampled = pd.concat([majority_downsampled, minority])

print("Random Undersampling")

print(undersampled["Target"].value_counts())

print()

"""
===========================================================================
                            SMOTE
===========================================================================

SMOTE

Synthetic Minority Over-sampling Technique

Creates synthetic samples instead of duplicating existing ones.
"""

smote = SMOTE(

    random_state=42

)

X_smote, y_smote = smote.fit_resample(

    X_train,

    y_train

)

print("SMOTE Distribution")

print(y_smote.value_counts())

print()

"""
===========================================================================
                        CLASS WEIGHT
===========================================================================

Many Machine Learning algorithms support

class_weight="balanced"

Example

LogisticRegression(class_weight="balanced")

DecisionTreeClassifier(class_weight="balanced")

RandomForestClassifier(class_weight="balanced")

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Credit Card Fraud

Normal Transactions

99000

Fraud Transactions

1000
↓
Highly Imbalanced

Possible Solutions

- SMOTE
- Oversampling
- Class Weight
- Evaluation using Precision,
  Recall and F1 Score

===========================================================================
                    BEST PRACTICES
===========================================================================

- Check class distribution before training.
- Apply SMOTE only on Training Data.
- Never oversample the Test Data.
- Use Stratified Train-Test Split.
- Evaluate using Precision, Recall and F1 Score
  instead of Accuracy alone.

===========================================================================
                            ERRORS
===========================================================================

1. Do not apply SMOTE before Train-Test Split.
2. Never oversample the Test Data.
3. Accuracy alone is misleading for imbalanced datasets.
4. Do not blindly remove majority samples.
5. Always inspect class distribution before training.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Imbalanced Data?
2. Why is Accuracy not reliable for imbalanced datasets?
3. What is Random Oversampling?
4. What is Random Undersampling?
5. What is SMOTE?
6. What is the advantage of SMOTE over Oversampling?
7. What is class_weight="balanced"?
8. Should SMOTE be applied before Train-Test Split?
9. Which evaluation metrics are preferred for imbalanced data?
10. Name some real-world examples of imbalanced datasets.

===========================================================================
"""