"""
===========================================================================
                LOGISTIC REGRESSION - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Classification?
- What is Logistic Regression?
- Why not Linear Regression?
- Types of Logistic Regression
- Regression vs Classification
- Machine Learning Workflow
- Applications
- Advantages
- Disadvantages

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("              LOGISTIC REGRESSION - INTRODUCTION")
print("=" * 80)
print()

print("First Five Records")
print(df.head())

print()

print("Dataset Shape :", df.shape)

print()

print("Target Classes")

print(df["target"].value_counts())

print()

"""
===========================================================================
WHAT IS CLASSIFICATION?
===========================================================================

Classification is a Supervised Machine Learning task
used to predict categories or classes.

Examples

Email

↓

Spam / Not Spam

------------------------------------------

Patient

↓

Disease / No Disease

------------------------------------------

Loan

↓

Approved / Rejected

------------------------------------------

Customer

↓

Churn / No Churn
"""

"""
===========================================================================
WHAT IS LOGISTIC REGRESSION?
===========================================================================

Logistic Regression is a Supervised Machine Learning
algorithm used for Classification problems.

Instead of predicting continuous values,
it predicts probabilities between 0 and 1.

These probabilities are converted into class labels.

Example

0.92

↓

Positive

------------------------------------------

0.15

↓

Negative
"""

"""
===========================================================================
WHY NOT LINEAR REGRESSION?
===========================================================================

Linear Regression

↓

Predicts Any Value

-10

45

102

250

Classification requires

↓

0 or 1

Therefore Logistic Regression uses
the Sigmoid Function to convert values
between 0 and 1.
"""

"""
===========================================================================
TYPES OF LOGISTIC REGRESSION
===========================================================================

1. Binary Logistic Regression

Two Classes

Example

Yes / No

Spam / Not Spam

------------------------------------------

2. Multiclass Logistic Regression

More than Two Classes

Example

Cat

Dog

Horse

------------------------------------------

3. Ordinal Logistic Regression

Ordered Categories

Example

Low

Medium

High
"""

"""
===========================================================================
REGRESSION VS CLASSIFICATION
===========================================================================

Regression

- Continuous Output
- Salary Prediction
- House Price Prediction

------------------------------------------

Classification

- Categorical Output
- Disease Prediction
- Fraud Detection
- Spam Detection
"""

# ==========================================================================
# Visualize Target Distribution
# ==========================================================================

plt.figure(figsize=(6,4))

df["target"].value_counts().plot(
    kind="bar"
)

plt.title("Target Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")

plt.tight_layout()

plt.show()

"""
===========================================================================
MACHINE LEARNING WORKFLOW
===========================================================================

Dataset

↓

Data Cleaning

↓

EDA

↓

Feature Engineering

↓

Train-Test Split

↓

Model Training

↓

Prediction

↓

Evaluation

↓

Deployment
"""

"""
===========================================================================
REAL WORLD APPLICATIONS
===========================================================================

- Disease Prediction
- Spam Email Detection
- Customer Churn Prediction
- Fraud Detection
- Loan Approval
- Sentiment Analysis
- Employee Attrition
- Credit Risk Analysis
"""

"""
===========================================================================
ADVANTAGES
===========================================================================

- Easy to understand.
- Fast to train.
- Produces probabilities.
- Works well for binary classification.
- Highly interpretable.
- Less prone to overfitting than many complex models.
"""

"""
===========================================================================
DISADVANTAGES
===========================================================================

- Assumes a linear decision boundary.
- Cannot model highly complex relationships.
- Sensitive to outliers.
- Performance decreases on non-linear data.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale numerical features.
- Handle missing values.
- Remove unnecessary outliers.
- Check class balance.
- Evaluate using multiple metrics.
- Use probability threshold carefully.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Using Logistic Regression for Regression problems.
2. Ignoring class imbalance.
3. Evaluating only using Accuracy.
4. Ignoring probability predictions.
5. Not scaling numerical features.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Logistic Regression

↓

Classification

------------------------------------------

Output

↓

Probability

------------------------------------------

Probability

↓

0 to 1

------------------------------------------

Decision

↓

Class Label
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Logistic Regression?
2. Why is it called Regression if it performs Classification?
3. Difference between Regression and Classification?
4. Why can't Linear Regression be used for Classification?
5. What type of output does Logistic Regression produce?
6. What are the types of Logistic Regression?
7. Give real-world applications of Logistic Regression.
8. Why is Logistic Regression popular?
9. What kind of problems does Logistic Regression solve?
10. Why does Logistic Regression predict probabilities?
"""