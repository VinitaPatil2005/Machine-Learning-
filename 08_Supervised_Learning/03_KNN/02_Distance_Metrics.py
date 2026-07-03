"""
===========================================================================
                K-NEAREST NEIGHBORS - DISTANCE METRICS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Why Distance Metrics?
- Euclidean Distance
- Manhattan Distance
- Minkowski Distance
- Hamming Distance
- Choosing K
- Odd vs Even K
- Curse of Dimensionality
- Feature Scaling
- Distance Visualization

===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from math import sqrt

print("=" * 80)
print("              K-NEAREST NEIGHBORS - DISTANCE METRICS")
print("=" * 80)
print()

# ==========================================================================
# Sample Points
# ==========================================================================

point1 = np.array([2, 3])
point2 = np.array([7, 8])

print("Point 1 :", point1)
print("Point 2 :", point2)
print()

"""
===========================================================================
WHY DISTANCE METRICS?
===========================================================================

KNN predicts using the nearest data points.

To determine which points are nearest,
it calculates the distance between observations.

Smaller Distance

↓

More Similar

Larger Distance

↓

Less Similar
"""

# ==========================================================================
# Euclidean Distance
# ==========================================================================

euclidean = sqrt(np.sum((point1 - point2) ** 2))

print("Euclidean Distance :", round(euclidean, 2))

"""
===========================================================================
EUCLIDEAN DISTANCE
===========================================================================

Formula

        __________________________
       / (x2-x1)^2 + (y2-y1)^2

Most commonly used distance metric.

Works well when data is continuous.
"""

# ==========================================================================
# Manhattan Distance
# ==========================================================================

manhattan = np.sum(np.abs(point1 - point2))

print("Manhattan Distance :", manhattan)

"""
===========================================================================
MANHATTAN DISTANCE
===========================================================================

Formula

|x2-x1| + |y2-y1|

Also called

City Block Distance

Useful when movement is along grids.
"""

# ==========================================================================
# Minkowski Distance
# ==========================================================================

p = 3

minkowski = (np.sum(np.abs(point1 - point2) ** p)) ** (1 / p)

print("Minkowski Distance :", round(minkowski, 2))

"""
===========================================================================
MINKOWSKI DISTANCE
===========================================================================

Generalized Distance Metric

When

p = 1

↓

Manhattan

------------------------------------------

p = 2

↓

Euclidean

------------------------------------------

p > 2

↓

General Minkowski
"""

# ==========================================================================
# Hamming Distance
# ==========================================================================

binary1 = np.array([1, 0, 1, 1, 0])
binary2 = np.array([1, 1, 1, 0, 0])

hamming = np.sum(binary1 != binary2)

print("Hamming Distance :", hamming)
print()

"""
===========================================================================
HAMMING DISTANCE
===========================================================================

Counts the number of positions
where two binary vectors differ.

Useful for

- Binary Features
- Text Classification
- DNA Sequences
"""

"""
===========================================================================
CHOOSING K
===========================================================================

Small K

↓

Sensitive to Noise

May Overfit

------------------------------------------

Large K

↓

Smooth Decision Boundary

May Underfit

Typical Values

3

5

7

9
"""

"""
===========================================================================
ODD VS EVEN K
===========================================================================

Binary Classification

Prefer Odd K

Reason

Avoid Ties

Example

K = 3

Class A = 2

Class B = 1

Prediction

↓

Class A
"""

"""
===========================================================================
CURSE OF DIMENSIONALITY
===========================================================================

As the number of features increases,

↓

Distance between points becomes similar.

↓

KNN performance decreases.

Solution

- Feature Selection
- PCA
- Remove unnecessary features
"""

"""
===========================================================================
FEATURE SCALING
===========================================================================

KNN depends on distance.

Features with larger values dominate
distance calculations.

Always scale features before training.

Common Methods

- StandardScaler
- MinMaxScaler
"""

# ==========================================================================
# Distance Visualization
# ==========================================================================

plt.figure(figsize=(6, 6))

plt.scatter(point1[0], point1[1], s=120, label="Point 1")
plt.scatter(point2[0], point2[1], s=120, label="Point 2")

plt.plot(
    [point1[0], point2[0]],
    [point1[1], point2[1]],
    linestyle="--",
    color="red"
)

plt.title("Euclidean Distance")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale numerical features.
- Try different values of K.
- Use odd K for binary classification.
- Remove irrelevant features.
- Compare multiple distance metrics.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Ignoring feature scaling.
2. Choosing K without validation.
3. Using Euclidean distance for categorical data.
4. Using too many irrelevant features.
5. Ignoring the curse of dimensionality.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Euclidean
↓

Straight Line

------------------------------------------

Manhattan
↓

City Block

------------------------------------------

Minkowski
↓

General Formula

------------------------------------------

Hamming
↓

Binary Difference
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why does KNN use distance metrics?
2. What is Euclidean Distance?
3. What is Manhattan Distance?
4. Difference between Euclidean and Manhattan Distance?
5. What is Minkowski Distance?
6. What is Hamming Distance?
7. Why is feature scaling important in KNN?
8. What is the curse of dimensionality?
9. Why should K usually be odd?
10. Which distance metric is most commonly used?
"""