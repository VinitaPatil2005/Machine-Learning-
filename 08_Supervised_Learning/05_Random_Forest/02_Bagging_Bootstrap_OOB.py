"""
===========================================================================
            RANDOM FOREST - BAGGING, BOOTSTRAP & OOB
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Bagging
- Bootstrap Sampling
- Out-of-Bag (OOB) Error
- Random Feature Selection
- Why Random Forest Works
- Bias-Variance Tradeoff
- Internal Working
- Example

===========================================================================
"""

import random
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("      RANDOM FOREST - BAGGING, BOOTSTRAP & OOB")
print("=" * 80)
print()

print("Dataset Shape :", df.shape)

print()

"""
===========================================================================
WHAT IS BAGGING?
===========================================================================

Bagging stands for

↓

Bootstrap Aggregating

Bagging trains multiple Decision Trees
independently on different Bootstrap samples.

Final Prediction

↓

Majority Voting (Classification)

Average (Regression)

Purpose

↓

Reduce Variance

↓

Reduce Overfitting
"""

"""
===========================================================================
BOOTSTRAP SAMPLING
===========================================================================

Bootstrap Sampling means creating multiple
datasets from the original dataset

using

Sampling WITH Replacement.

Example

Original Dataset

1 2 3 4 5

Bootstrap Sample

2 4 1 4 5

Notice

↓

4 appears twice.

3 is missing.

This is completely valid.
"""

# ==========================================================================
# Bootstrap Sampling Example
# ==========================================================================

original = list(range(1,11))

bootstrap = random.choices(original, k=len(original))

print("Original Dataset")

print(original)

print()

print("Bootstrap Sample")

print(bootstrap)

print()

"""
===========================================================================
WHY WITH REPLACEMENT?
===========================================================================

Each sample has equal probability
of being selected multiple times.

Advantages

↓

Creates different datasets

↓

Each Decision Tree becomes different

↓

Improves Diversity
"""

"""
===========================================================================
OUT OF BAG (OOB)
===========================================================================

Some observations are NOT selected
during Bootstrap Sampling.

These are called

↓

Out-of-Bag Samples

OOB Samples are used

↓

For Validation

without creating a separate validation dataset.
"""

# ==========================================================================
# OOB Example
# ==========================================================================

oob = list(set(original) - set(bootstrap))

print("Out of Bag Samples")

print(oob)

print()

"""
===========================================================================
RANDOM FEATURE SELECTION
===========================================================================

Random Forest does NOT use
all features for every split.

Instead

↓

Random subset of features

↓

Choose Best Split

Advantages

↓

Trees become less correlated

↓

Better Generalization

===========================================================================
WHY RANDOM FOREST WORKS?
===========================================================================

Different Bootstrap Samples

+

Random Features

↓

Different Trees

↓

Less Correlation

↓

Majority Voting

↓

Higher Accuracy

===========================================================================
BIAS VARIANCE TRADEOFF
===========================================================================

Decision Tree

↓

Low Bias

High Variance

------------------------------------------

Random Forest

↓

Low Bias

Low Variance

Reason

↓

Average of Multiple Trees
"""

"""
===========================================================================
INTERNAL WORKING
===========================================================================

Dataset

↓

Bootstrap Sampling

↓

Decision Tree 1

Decision Tree 2

Decision Tree 3

Decision Tree 4

Decision Tree N

↓

Majority Voting

↓

Final Prediction
"""

# ==========================================================================
# Visualization
# ==========================================================================

stages = [

    "Dataset",

    "Bootstrap",

    "Trees",

    "Voting",

    "Prediction"

]

plt.figure(figsize=(8,4))

plt.plot(

    range(len(stages)),

    [1]*len(stages),

    marker="o",

    linewidth=2

)

plt.xticks(

    range(len(stages)),

    stages

)

plt.yticks([])

plt.title("Random Forest Workflow")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
ADVANTAGES OF BAGGING
===========================================================================

- Reduces Overfitting
- Improves Stability
- Handles Noise Better
- Better Generalization
- Higher Accuracy

===========================================================================
BEST PRACTICES
===========================================================================

- Use many trees.
- Enable OOB Score.
- Tune max_features.
- Tune max_depth.
- Compare OOB and Test Accuracy.


===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Bagging?
2. What is Bootstrap Sampling?
3. Why is Sampling done with Replacement?
4. What are OOB Samples?
5. What is OOB Score?
6. Why does Random Forest use Random Features?
7. Why is Random Forest less prone to Overfitting?
8. Difference between Bagging and Boosting?
9. What is Bias-Variance Tradeoff?
10. Explain the internal working of Random Forest.
"""