"""
===========================================================================
                    RANDOM FOREST - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Random Forest?
- Ensemble Learning
- Bagging
- Multiple Decision Trees
- Voting
- Averaging
- Classification vs Regression
- Applications
- Advantages
- Disadvantages

===========================================================================
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("                RANDOM FOREST - INTRODUCTION")
print("=" * 80)
print()

print("First Five Records")

print(df.head())

print()

print("Dataset Shape :", df.shape)

print()

print("Target Distribution")

print(df["target"].value_counts())

print()

"""
===========================================================================
WHAT IS RANDOM FOREST?
===========================================================================

Random Forest is a Supervised Machine Learning algorithm
used for both Classification and Regression.

It combines multiple Decision Trees to make
more accurate and stable predictions.

Instead of relying on one tree,
Random Forest combines the predictions of many trees.
"""

"""
===========================================================================
ENSEMBLE LEARNING
===========================================================================

Ensemble Learning means combining multiple models
to improve prediction performance.

Many Weak Learners

↓

One Strong Learner

Random Forest is an Ensemble Learning algorithm.
"""

"""
===========================================================================
WORKING OF RANDOM FOREST
===========================================================================

Dataset

↓

Bootstrap Sampling

↓

Create Multiple Decision Trees

↓

Each Tree Makes Prediction

↓

Combine Predictions

↓

Final Output
"""

"""
===========================================================================
CLASSIFICATION
===========================================================================

Each Decision Tree votes.

Example

Tree 1 → Benign

Tree 2 → Benign

Tree 3 → Malignant

Tree 4 → Benign

Tree 5 → Benign

Majority Vote

↓

Benign
"""

"""
===========================================================================
REGRESSION
===========================================================================

Each Tree predicts a value.

Example

210000

220000

215000

225000

Average

↓

217500
"""

# ==========================================================================
# Target Distribution
# ==========================================================================

plt.figure(figsize=(6,4))

df["target"].value_counts().plot(kind="bar")

plt.title("Target Distribution")

plt.xlabel("Class")

plt.ylabel("Count")

plt.tight_layout()

plt.show()

"""
===========================================================================
APPLICATIONS
===========================================================================

- Disease Prediction
- Fraud Detection
- Customer Churn Prediction
- Stock Market Analysis
- Credit Risk
- Recommendation Systems

===========================================================================
ADVANTAGES
===========================================================================

- High Accuracy
- Less Overfitting
- Handles Large Datasets
- Handles Missing Values
- Provides Feature Importance
- Works for Classification and Regression

===========================================================================
DISADVANTAGES
===========================================================================

- Slower than Decision Tree
- More Memory Usage
- Difficult to Interpret
- Large Models

===========================================================================
BEST PRACTICES
===========================================================================

- Tune n_estimators.
- Tune max_depth.
- Analyze Feature Importance.
- Use OOB Score.
- Compare different hyperparameters.

===========================================================================
ERRORS
===========================================================================

1. Using too few trees.
2. Ignoring feature importance.
3. Not tuning hyperparameters.
4. Evaluating only on training data.
5. Building unnecessarily large forests.

===========================================================================
MEMORY TIPS
===========================================================================

Many Trees
↓
Voting
↓
Final Prediction
↓
Better Accuracy

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Random Forest?
2. Why is it called Random Forest?
3. What is Ensemble Learning?
4. Difference between Decision Tree and Random Forest?
5. Why is Random Forest more accurate?
6. Can Random Forest perform regression?
7. What are its advantages?
8. What are its disadvantages?
9. Why is Random Forest less prone to overfitting?
10. Give real-world applications.
"""