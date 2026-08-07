"""
===========================================================================
                    SUPPORT VECTOR MACHINE (SVM) - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is SVM?
- Supervised Learning
- Classification and Regression
- Why SVM?
- Working of SVM
- Support Vectors
- Decision Boundary
- Advantages
- Disadvantages
- Applications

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
print("            SUPPORT VECTOR MACHINE (SVM) - INTRODUCTION")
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

# ==========================================================================
# Target Distribution Visualization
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
WHAT IS SUPPORT VECTOR MACHINE (SVM)?
===========================================================================

Support Vector Machine (SVM) is a powerful Supervised Machine Learning
algorithm used for

- Classification
- Regression

Its main objective is to find the BEST DECISION BOUNDARY
that separates different classes.

Instead of simply separating classes,

SVM finds the boundary with the MAXIMUM MARGIN.

This makes the model robust and less prone to overfitting.

"""

"""
===========================================================================
SUPERVISED LEARNING
===========================================================================

Training Data

↓

Learn Decision Boundary

↓

Predict New Data

SVM requires labeled data for training.

"""

"""
===========================================================================
WHY DO WE USE SVM?
===========================================================================

Suppose we have two classes.

Many lines can separate them.

Question

Which line is the BEST?

Answer

The line having the

MAXIMUM MARGIN

is selected.

This is why SVM usually performs better than
many traditional classifiers.

"""

"""
===========================================================================
WORKING OF SVM
===========================================================================

Dataset

↓

Find Support Vectors

↓

Create Hyperplane

↓

Maximize Margin

↓

Classification

"""

"""
===========================================================================
CLASSIFICATION USING SVM
===========================================================================

Example

Email

↓

Spam

or

Not Spam

------------------------------------------

Patient

↓

Cancer

or

Healthy

------------------------------------------

Loan

↓

Approved

or

Rejected

"""

"""
===========================================================================
REGRESSION USING SVM
===========================================================================

SVM can also perform regression.

Algorithm

↓

Support Vector Regression (SVR)

Example

House Price Prediction

Temperature Prediction

Stock Price Prediction

"""

"""
===========================================================================
KEY CONCEPTS
===========================================================================

Support Vectors

↓

Closest Data Points

------------------------------------------

Hyperplane

↓

Decision Boundary

------------------------------------------

Margin

↓

Distance between

Support Vectors

and

Hyperplane

===========================================================================
ADVANTAGES
===========================================================================

- High Accuracy
- Works well for High Dimensional Data
- Effective for Small Datasets
- Robust against Overfitting
- Supports Linear and Non-Linear Data

===========================================================================
DISADVANTAGES
===========================================================================

- Slow on Large Datasets
- Requires Feature Scaling
- Difficult to Interpret
- Choosing Kernel can be Challenging

===========================================================================
REAL-WORLD APPLICATIONS
===========================================================================

- Face Recognition
- Image Classification
- Cancer Detection
- Text Classification
- Handwriting Recognition
- Fraud Detection
- Bioinformatics
- Sentiment Analysis

===========================================================================
WHEN TO USE SVM?
===========================================================================

Use SVM when

- Dataset is Small or Medium
- Features are High Dimensional
- Clear Margin exists

Avoid SVM when

- Dataset is Extremely Large
- Training Speed is Important

===========================================================================
BEST PRACTICES
===========================================================================

- Always Scale Features
- Choose Correct Kernel
- Tune Hyperparameters
- Compare Different Kernels
- Validate using Cross Validation

===========================================================================
COMMON MISTAKES
===========================================================================

1. Ignoring Feature Scaling

2. Choosing Wrong Kernel

3. Very Large Value of C

4. Ignoring Gamma

5. Evaluating only Training Accuracy

===========================================================================
TIME COMPLEXITY
===========================================================================

Training

Approximately

O(n²) to O(n³)

Prediction

O(number of support vectors)

Space Complexity

O(n × features)

===========================================================================
MEMORY TRICK
===========================================================================

Support Vectors

↓

Maximum Margin

↓

Best Hyperplane

↓

Classification

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is SVM?

2. Why is SVM called Support Vector Machine?

3. Why is Feature Scaling necessary in SVM?

4. What is a Hyperplane?

5. What is Margin?

6. What are Support Vectors?

7. Difference between SVC and SVR?

8. Advantages of SVM?

9. Disadvantages of SVM?

10. Where is SVM used in real life?

===========================================================================
"""