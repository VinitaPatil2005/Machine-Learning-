"""
===========================================================================
            SUPPORT VECTOR MACHINE - HYPERPLANE & KERNELS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Hyperplane
- Decision Boundary
- Support Vectors
- Margin
- Maximum Margin
- Hard Margin
- Soft Margin
- Kernel Trick
- Linear Kernel
- Polynomial Kernel
- RBF Kernel
- Sigmoid Kernel
- Choosing the Right Kernel

===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("           SUPPORT VECTOR MACHINE - HYPERPLANE & KERNELS")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS A HYPERPLANE?
===========================================================================

A Hyperplane is the Decision Boundary that separates
different classes.

Example (2 Features)

            Class A

●      ●       ●

-------------------------  ← Hyperplane

      ○      ○       ○

            Class B

For

2 Features

↓

Hyperplane = Line

------------------------------------------

3 Features

↓

Hyperplane = Plane

------------------------------------------

More than 3 Features

↓

Hyperplane = Mathematical Plane

"""

"""
===========================================================================
DECISION BOUNDARY
===========================================================================

Decision Boundary

↓

Separates Different Classes.

Many Decision Boundaries are possible.

SVM chooses the

BEST

Decision Boundary.

"""

"""
===========================================================================
SUPPORT VECTORS
===========================================================================

Support Vectors are

The Data Points

Closest

to the Hyperplane.

These points decide

the position of the Hyperplane.

If Support Vectors move,

Hyperplane also changes.

"""

"""
===========================================================================
MARGIN
===========================================================================

Margin

=

Distance between

Support Vectors

and

Hyperplane

SVM tries to

MAXIMIZE

this Margin.

Larger Margin

↓

Better Generalization

"""

"""
===========================================================================
MAXIMUM MARGIN CLASSIFIER
===========================================================================

Many Hyperplanes are possible.

SVM chooses

the Hyperplane

having

Maximum Margin.

Reason

↓

Less Overfitting

↓

Better Prediction

"""

"""
===========================================================================
HARD MARGIN SVM
===========================================================================

Used when

↓

Data is perfectly separable.

Characteristics

- No Misclassification
- Very Strict

Disadvantage

Sensitive to Noise

"""

"""
===========================================================================
SOFT MARGIN SVM
===========================================================================

Used when

↓

Data is NOT perfectly separable.

Allows

Small Misclassification

Advantages

- Handles Noise
- Better Generalization

Most Real-World Problems

↓

Use Soft Margin

"""

"""
===========================================================================
KERNEL TRICK
===========================================================================

Suppose data cannot be separated

using a Straight Line.

Kernel Trick

↓

Transforms Data

into Higher Dimensions

where

Linear Separation

becomes possible.

Without explicitly calculating

higher dimensional coordinates.

"""

"""
===========================================================================
LINEAR KERNEL
===========================================================================

Used when

↓

Data is Linearly Separable.

Formula

K(x,y)

=

x · y

Advantages

- Fast
- Simple
- Less Memory

"""

"""
===========================================================================
POLYNOMIAL KERNEL
===========================================================================

Used when

↓

Relationship is Polynomial.

Formula

(x·y + c)^d

Parameters

degree

coef0

Suitable for

Medium Complexity Data

"""

"""
===========================================================================
RBF KERNEL
===========================================================================

RBF

=

Radial Basis Function

Most Popular Kernel

Formula

exp(-γ||x-y||²)

Advantages

- Handles Complex Data
- Excellent Accuracy

Disadvantage

Needs Gamma Tuning

"""

"""
===========================================================================
SIGMOID KERNEL
===========================================================================

Formula

tanh(ax·y + c)

Looks similar

to Neural Networks.

Rarely used

compared to

Linear

Polynomial

RBF

"""

"""
===========================================================================
WHICH KERNEL SHOULD YOU CHOOSE?
===========================================================================

Linear Data

↓

Linear Kernel

------------------------------------------

Slightly Complex Data

↓

Polynomial Kernel

------------------------------------------

Highly Nonlinear Data

↓

RBF Kernel

------------------------------------------

Neural Network Style

↓

Sigmoid Kernel

"""

"""
===========================================================================
COMPARISON OF KERNELS
===========================================================================

Linear

- Fast
- Simple
- Large Datasets

------------------------------------------

Polynomial

- Curved Decision Boundary
- Medium Complexity

------------------------------------------

RBF

- Highest Accuracy
- Most Popular
- Handles Complex Patterns

------------------------------------------

Sigmoid

- Less Frequently Used

"""

# ==========================================================================
# Simple Kernel Comparison Visualization
# ==========================================================================

kernels = ["Linear", "Polynomial", "RBF", "Sigmoid"]

accuracy = [82, 88, 96, 80]

plt.figure(figsize=(8,5))

plt.bar(kernels, accuracy)

plt.title("Illustrative Comparison of Kernel Performance")

plt.xlabel("Kernel")

plt.ylabel("Illustrative Accuracy (%)")

plt.ylim(70,100)

plt.grid(axis="y")

plt.tight_layout()

plt.show()

"""
===========================================================================
HARD MARGIN vs SOFT MARGIN
===========================================================================

Hard Margin

- No Errors
- Sensitive to Noise

------------------------------------------

Soft Margin

- Allows Small Errors
- Better Generalization
- Used in Practice

"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Always Scale Features
- Start with RBF Kernel
- Tune C
- Tune Gamma
- Compare Multiple Kernels

"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

1. Ignoring Feature Scaling

2. Choosing Wrong Kernel

3. Very Large C

4. Very Large Gamma

5. Using Linear Kernel for Nonlinear Data

"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Support Vectors

↓

Maximum Margin

↓

Hyperplane

↓

Kernel

↓

Prediction

"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is a Hyperplane?

2. What are Support Vectors?

3. Why are they called Support Vectors?

4. What is Margin?

5. Difference between Hard Margin and Soft Margin?

6. What is Kernel Trick?

7. Why is RBF Kernel most popular?

8. Difference between Linear and RBF Kernel?

9. Which Kernel is fastest?

10. Which Kernel should be used for nonlinear data?

===========================================================================
"""