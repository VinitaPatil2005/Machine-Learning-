"""
===========================================================================
                        TRAIN TEST SPLIT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("                      TRAIN TEST SPLIT")
print("=" * 80)

print()

print(df.head())

print()

"""
===========================================================================
                    WHAT IS TRAIN TEST SPLIT?
===========================================================================

Before training a Machine Learning model,the dataset is divided into

- Training Data
- Testing Data

Training Data

↓

Used to train the model.

Testing Data

↓

Used to evaluate the model.

Without Test Data, we cannot measure model performance.
"""

"""
===========================================================================
                    MACHINE LEARNING WORKFLOW
===========================================================================

Dataset
↓
Preprocessing
↓
Train-Test Split
↓
Train Model
↓
Prediction
↓
Evaluation
"""

"""
===========================================================================
                    FEATURES AND TARGET
===========================================================================

Features (X)

Input columns used to train the model.

Target (y)

Output column that the model predicts.

Titanic Dataset

Features

- Pclass
- Sex
- Age
- Fare

Target

- Survived
"""

# ==========================================================================
# Data Cleaning
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# ==========================================================================
# Encode Categorical Columns
# ==========================================================================

df = pd.get_dummies(

    df,

    columns=["Sex", "Embarked"],

    drop_first=True

)

# ==========================================================================
# Select Features
# ==========================================================================

X = df[

    [

        "Pclass",

        "Age",

        "Fare",

        "Sex_male",

        "Embarked_Q",

        "Embarked_S"

    ]

]

# ==========================================================================
# Target Variable
# ==========================================================================

y = df["Survived"]

print("Features")

print(X.head())

print()

print("Target")

print(y.head())

print()

"""
===========================================================================
                    TRAIN TEST SPLIT
===========================================================================

Syntax

train_test_split()

Returns

X_train

X_test

y_train

y_test
"""

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)

print("Training Features")

print(X_train.shape)

print()

print("Testing Features")

print(X_test.shape)

print()

print("Training Target")

print(y_train.shape)

print()

print("Testing Target")

print(y_test.shape)

print()

"""
===========================================================================
                    test_size
===========================================================================

Specifies

Testing Data Percentage.

Example

0.20

↓

80%

Training

20%

Testing
"""

"""
===========================================================================
                    random_state
===========================================================================

Ensures

Same split every time.

Useful for

- Reproducibility
- Research
- Debugging
"""

"""
===========================================================================
                    shuffle
===========================================================================

Default

True

Randomly shuffles the dataset before splitting.
"""

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.25,

    shuffle=True,

    random_state=42

)

print("Shuffle Example")

print(X_train.shape)

print()

"""
===========================================================================
                    stratify
===========================================================================

Maintains the same class distribution in both Training and Testing data.

Useful for Classification Problems.
"""

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("Stratified Split")

print(y_train.value_counts())

print()

print(y_test.value_counts())

print()

"""
===========================================================================
                    COMMON SPLIT RATIOS
===========================================================================

80 : 20
↓
Most Common

------------------------------------

75 : 25
↓
Large Dataset

------------------------------------

70 : 30
↓
Sometimes Used

------------------------------------

90 : 10
↓
Very Large Dataset

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Hospital Dataset

10000 Records
↓
8000

Training
↓
2000

Testing
↓
Predict Disease
↓
Evaluate Accuracy

===========================================================================
                    BEST PRACTICES
===========================================================================

- Perform Train-Test Split before Feature Scaling.
- Perform Train-Test Split before applying SimpleImputer.
- Fit preprocessing techniques only on Training Data.
- Transform Testing Data using the fitted objects.
- Always keep Testing Data completely unseen.

===========================================================================
                            ERRORS
===========================================================================

1. Never train and test on the same dataset.
2. Do not scale the complete dataset before Train-Test Split.
3. Do not perform encoding using information from the Test Data.
4. Do not change the Test Data after splitting.
5. Always use random_state for reproducible results.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Train-Test Split?
2. Why is Train-Test Split necessary?
3. What are Features and Target?
4. What does test_size mean?
5. Why is random_state used?
6. What is stratify?
7. What is shuffle?
8. What is data leakage?
9. Which preprocessing steps should be performed after Train-Test Split?
10. What is the most commonly used Train-Test ratio?

===========================================================================
"""