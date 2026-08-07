"""
===========================================================================
                    DECISION TREE - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Decision Tree?
- Supervised Learning
- Tree Terminology
- Root Node
- Internal Node
- Leaf Node
- Splitting
- Branch
- Depth
- Types of Decision Trees
- Workflow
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
print("                 DECISION TREE - INTRODUCTION")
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
WHAT IS DECISION TREE?
===========================================================================

Decision Tree is a Supervised Machine Learning algorithm
used for both Classification and Regression.

It learns by repeatedly splitting the dataset into
smaller subsets based on feature values.

The final prediction is made by following the path
from the Root Node to a Leaf Node.
"""

"""
===========================================================================
SUPERVISED LEARNING
===========================================================================

Training Data

↓

Learn Decision Rules

↓

Build Tree

↓

Prediction

Decision Trees require labeled data.
"""

"""
===========================================================================
TREE TERMINOLOGY
===========================================================================

Root Node

↓

Starting node of the tree.

Contains the complete dataset.

------------------------------------------

Internal Node

↓

Represents a decision or condition.

------------------------------------------

Leaf Node

↓

Final prediction.

Contains class label or predicted value.

------------------------------------------

Branch

↓

Connection between nodes.

------------------------------------------

Depth

↓

Maximum number of levels from
Root Node to Leaf Node.
"""

"""
===========================================================================
WORKING OF DECISION TREE
===========================================================================

Dataset

↓

Choose Best Feature

↓

Split Dataset

↓

Repeat Splitting

↓

Leaf Node

↓

Prediction
"""

"""
===========================================================================
TYPES OF DECISION TREE
===========================================================================

Classification Tree

↓

Predicts Categories

Example

Spam / Not Spam

------------------------------------------

Regression Tree

↓

Predicts Continuous Values

Example

House Price
"""

# ==========================================================================
# Target Distribution
# ==========================================================================

plt.figure(figsize=(6,4))

df["target"].value_counts().plot(kind="bar")

plt.title("Target Class Distribution")

plt.xlabel("Class")

plt.ylabel("Count")

plt.tight_layout()

plt.show()

"""
===========================================================================
APPLICATIONS
===========================================================================

- Disease Prediction
- Credit Risk Analysis
- Loan Approval
- Customer Churn Prediction
- Fraud Detection
- Recommendation Systems
"""

"""
===========================================================================
ADVANTAGES
===========================================================================

- Easy to understand.
- Easy to visualize.
- No feature scaling required.
- Handles numerical and categorical data.
- Works for classification and regression.
"""

"""
===========================================================================
DISADVANTAGES
===========================================================================

- Can overfit easily.
- Sensitive to noisy data.
- Small changes in data can change the tree.
- Lower accuracy than ensemble methods.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Prune the tree.
- Limit tree depth.
- Remove unnecessary features.
- Evaluate using multiple metrics.
- Compare with ensemble methods.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Growing a very deep tree.
2. Ignoring overfitting.
3. Not tuning hyperparameters.
4. Evaluating only on training data.
5. Ignoring feature importance.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Root Node
↓
Split
↓
Internal Node
↓
Leaf Node
↓
Prediction
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is a Decision Tree?
2. Why is Decision Tree called a Tree?
3. Difference between Root Node and Leaf Node?
4. Can Decision Tree perform regression?
5. Why doesn't Decision Tree require feature scaling?
6. What are the advantages of Decision Tree?
7. What are the disadvantages?
8. Give real-world applications.
9. What is tree depth?
10. What is a branch in Decision Tree?
"""