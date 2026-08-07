"""
===========================================================================
                NAIVE BAYES - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Feature Scaling
- Gaussian Naive Bayes
- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Compare Models
- Predictions
- Probability Prediction

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import (
    GaussianNB,
    MultinomialNB,
    BernoulliNB
)
from sklearn.metrics import accuracy_score

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("                 NAIVE BAYES IMPLEMENTATION")
print("=" * 80)
print()

print("First Five Records")

print(df.head())

print()

print("Dataset Shape :", df.shape)

print()

# ==========================================================================
# Features and Target
# ==========================================================================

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

print("Training Shape :", X_train.shape)

print("Testing Shape  :", X_test.shape)

print()

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(

    X_train

)

X_test_scaled = scaler.transform(

    X_test

)

print("Feature Scaling Completed")

print()

"""
===========================================================================
NOTE ABOUT SCALING
===========================================================================

GaussianNB

- Can work with original data.
- Scaling is optional.

MultinomialNB

- Requires Non-negative Features.

BernoulliNB

- Works with Binary Features.

For demonstration purposes,
we use scaled data for GaussianNB
and binary data for BernoulliNB.
"""

# ==========================================================================
# Gaussian Naive Bayes
# ==========================================================================

gaussian_model = GaussianNB()

gaussian_model.fit(

    X_train_scaled,

    y_train

)

gaussian_prediction = gaussian_model.predict(

    X_test_scaled

)

gaussian_accuracy = accuracy_score(

    y_test,

    gaussian_prediction

)

print("GaussianNB Accuracy :", round(gaussian_accuracy,4))

print()

# ==========================================================================
# Multinomial Naive Bayes
# ==========================================================================

X_train_multi = X_train - X_train.min().min()

X_test_multi = X_test - X_train.min().min()

multinomial_model = MultinomialNB()

multinomial_model.fit(

    X_train_multi,

    y_train

)

multinomial_prediction = multinomial_model.predict(

    X_test_multi

)

multinomial_accuracy = accuracy_score(

    y_test,

    multinomial_prediction

)

print("MultinomialNB Accuracy :", round(multinomial_accuracy,4))

print()

# ==========================================================================
# Bernoulli Naive Bayes
# ==========================================================================

X_train_binary = (X_train > X_train.mean()).astype(int)

X_test_binary = (X_test > X_train.mean()).astype(int)

bernoulli_model = BernoulliNB()

bernoulli_model.fit(

    X_train_binary,

    y_train

)

bernoulli_prediction = bernoulli_model.predict(

    X_test_binary

)

bernoulli_accuracy = accuracy_score(

    y_test,

    bernoulli_prediction

)

print("BernoulliNB Accuracy :", round(bernoulli_accuracy,4))

print()

# ==========================================================================
# Accuracy Comparison
# ==========================================================================

results = pd.DataFrame({

    "Model":[

        "GaussianNB",

        "MultinomialNB",

        "BernoulliNB"

    ],

    "Accuracy":[

        gaussian_accuracy,

        multinomial_accuracy,

        bernoulli_accuracy

    ]

})

print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print()

print(results)

print()

plt.figure(figsize=(8,5))

plt.bar(

    results["Model"],

    results["Accuracy"]

)

plt.xlabel("Naive Bayes Models")

plt.ylabel("Accuracy")

plt.title("Naive Bayes Model Comparison")

plt.grid(axis="y")

plt.tight_layout()

plt.show()

# ==========================================================================
# Prediction Example
# ==========================================================================

new_sample = X.iloc[:5]

new_scaled = scaler.transform(

    new_sample

)

prediction = gaussian_model.predict(

    new_scaled

)

probability = gaussian_model.predict_proba(

    new_scaled

)

print("=" * 80)
print("NEW SAMPLE PREDICTION")
print("=" * 80)

print()

print("Predicted Classes")

print(prediction)

print()

print("Prediction Probabilities")

print(probability)

print()

"""
===========================================================================
WHICH MODEL SHOULD YOU USE?
===========================================================================

GaussianNB

- Continuous Numerical Data

------------------------------------------

MultinomialNB

- Count Data
- NLP
- Text Classification

------------------------------------------

BernoulliNB

- Binary Features

------------------------------------------

ComplementNB

- Imbalanced Text Data
"""

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset

↓

Train Test Split

↓

Choose Naive Bayes Variant

↓

Train Model

↓

Prediction

↓

Probability Prediction

↓

Model Comparison
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Select the Correct Naive Bayes Variant.
- Clean Data Properly.
- Use TF-IDF for Text Data.
- Compare Multiple Models.
- Evaluate using Test Data.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Choosing the Wrong Variant.
- Ignoring Data Type.
- Using GaussianNB for Count Data.
- Ignoring Zero Probability Problem.
- Evaluating only Training Accuracy.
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

Dataset

↓

Choose Variant

↓

Train

↓

Predict

↓

Compare
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Which Naive Bayes model is used for Numerical Data?

2. Which Naive Bayes model is used for Text Classification?

3. Which Naive Bayes model works with Binary Features?

4. Why can't MultinomialNB handle Negative Values?

5. Why is GaussianNB suitable for Continuous Data?

6. How do you compare different Naive Bayes models?

7. Which model is best for Spam Detection?

8. What is predict_proba()?

9. Why is BernoulliNB used for Binary Data?

10. Which Naive Bayes variant would you choose for NLP?

===========================================================================
"""