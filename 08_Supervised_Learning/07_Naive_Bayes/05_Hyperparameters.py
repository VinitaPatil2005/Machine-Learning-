"""
===========================================================================
                    NAIVE BAYES - HYPERPARAMETERS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- var_smoothing
- alpha
- fit_prior
- class_prior
- binarize
- Hyperparameter Comparison

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import (
    GaussianNB,
    BernoulliNB
)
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
# GaussianNB Hyperparameter Comparison
# ==========================================================================

var_values = [

    1e-12,

    1e-10,

    1e-9,

    1e-8,

    1e-7

]

results = []

for value in var_values:

    model = GaussianNB(

        var_smoothing=value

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

        "var_smoothing":value,

        "Accuracy":round(accuracy,4)

    })

results = pd.DataFrame(results)

print("=" * 80)
print("GAUSSIAN NAIVE BAYES HYPERPARAMETER COMPARISON")
print("=" * 80)

print()

print(results)

print()

# ==========================================================================
# Accuracy Plot
# ==========================================================================

plt.figure(figsize=(8,5))

plt.plot(

    results["var_smoothing"].astype(str),

    results["Accuracy"],

    marker="o",

    linewidth=2

)

plt.xlabel("var_smoothing")

plt.ylabel("Accuracy")

plt.title("GaussianNB Hyperparameter Comparison")

plt.grid(True)

plt.tight_layout()

plt.show()

# ==========================================================================
# BernoulliNB Hyperparameter Comparison
# ==========================================================================

X_train_binary = (X_train > X_train.mean()).astype(int)

X_test_binary = (X_test > X_train.mean()).astype(int)

alpha_values = [

    0.1,

    0.5,

    1.0,

    2.0,

    5.0

]

bernoulli_results = []

for alpha in alpha_values:

    model = BernoulliNB(

        alpha=alpha,

        fit_prior=True

    )

    model.fit(

        X_train_binary,

        y_train

    )

    prediction = model.predict(

        X_test_binary

    )

    accuracy = accuracy_score(

        y_test,

        prediction

    )

    bernoulli_results.append({

        "alpha":alpha,

        "Accuracy":round(accuracy,4)

    })

bernoulli_results = pd.DataFrame(

    bernoulli_results

)

print("=" * 80)
print("BERNOULLI NAIVE BAYES HYPERPARAMETER COMPARISON")
print("=" * 80)

print()

print(bernoulli_results)

print()

plt.figure(figsize=(8,5))

plt.plot(

    bernoulli_results["alpha"],

    bernoulli_results["Accuracy"],

    marker="o",

    linewidth=2

)

plt.xlabel("Alpha")

plt.ylabel("Accuracy")

plt.title("BernoulliNB Hyperparameter Comparison")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
IMPORTANT HYPERPARAMETERS
===========================================================================

var_smoothing

- Used only in GaussianNB.

Purpose

- Adds a small value to variance.
- Prevents division by zero.
- Improves Numerical Stability.

Default

1e-9

------------------------------------------

alpha

- Laplace Smoothing Parameter.

Used by

- MultinomialNB
- BernoulliNB
- ComplementNB

Purpose

- Prevents Zero Probability.
- Handles Unseen Features.

Small Alpha

- Less Smoothing

Large Alpha

- More Smoothing

Default

1.0

------------------------------------------

fit_prior

Options

- True
- False

True

- Learn Prior Probabilities
  from Training Data.

False

- Assume Uniform Class Distribution.

------------------------------------------

class_prior

Purpose

- Manually Specify Class Probabilities.

Example

class_prior=[0.3,0.7]

Useful when

- Prior Knowledge Exists.

------------------------------------------

binarize

Used by

- BernoulliNB

Purpose

- Converts Numerical Features
  into Binary Values.

Default

0.0
"""

"""
===========================================================================
WHEN TO CHANGE HYPERPARAMETERS
===========================================================================

var_smoothing

- Numerical Stability Issues.

------------------------------------------

alpha

- Zero Probability Problem.
- Text Classification.

------------------------------------------

fit_prior

- Dataset is Balanced
  or Prior Knowledge Exists.

------------------------------------------

class_prior

- Known Class Distribution.

------------------------------------------

binarize

- Binary Feature Creation.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Use GaussianNB for Continuous Data.
- Use MultinomialNB for Text Counts.
- Use BernoulliNB for Binary Features.
- Tune Alpha for NLP Problems.
- Keep var_smoothing near Default unless necessary.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Ignoring Alpha.
- Using Wrong Naive Bayes Variant.
- Ignoring Class Distribution.
- Using BernoulliNB without Binary Features.
- Changing var_smoothing unnecessarily.
"""

"""
===========================================================================
TIME COMPLEXITY
===========================================================================

Training

- O(n × d)

Prediction

- O(c × d)

Space Complexity

- O(c × d)

where

n = Number of Samples

d = Number of Features

c = Number of Classes
"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Variant

↓

Hyperparameter

↓

Train

↓

Compare

↓

Best Model
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is var_smoothing?

2. Why is var_smoothing needed?

3. What is Alpha?

4. Why is Laplace Smoothing important?

5. What is fit_prior?

6. What is class_prior?

7. What is binarize?

8. Which Naive Bayes variants use Alpha?

9. Which variant uses var_smoothing?

10. Which hyperparameter prevents Zero Probability?

===========================================================================
"""