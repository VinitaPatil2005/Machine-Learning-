"""
===========================================================================
                    NAIVE BAYES - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Naive Bayes?
- Why is it called Naive?
- Supervised Learning
- Classification
- Probability
- Working of Naive Bayes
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
print("                    NAIVE BAYES - INTRODUCTION")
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
WHAT IS NAIVE BAYES?
===========================================================================

Naive Bayes is a Supervised Machine Learning algorithm
used mainly for Classification problems.

It predicts the class of a new observation using

- Bayes Theorem
- Probability

Naive Bayes calculates the probability of every class
and selects the class having the highest probability.

Prediction

↓

Highest Probability

↓

Final Class
"""

"""
===========================================================================
WHY IS IT CALLED "NAIVE"?
===========================================================================

The word "Naive" means

- Simple Assumption

Naive Bayes assumes

- Every Feature is Independent of every other Feature.

Example

Suppose we predict whether an Email is Spam.

Features

- Contains "Free"
- Contains "Offer"
- Contains "Money"

Naive Bayes assumes these features are independent,
even though they may actually be related.

This assumption makes the algorithm simple and fast.
"""

"""
===========================================================================
SUPERVISED LEARNING
===========================================================================

Training Data

↓

Learn Patterns

↓

Predict Class of New Data

Naive Bayes requires

- Input Features
- Target Labels
"""

"""
===========================================================================
PROBABILITY
===========================================================================

Probability measures the chance
that an event will occur.

Range

0

↓

1

Example

Probability of Rain

0.80

↓

80% Chance of Rain
"""

"""
===========================================================================
WORKING OF NAIVE BAYES
===========================================================================

Dataset

↓

Calculate Probabilities

↓

Apply Bayes Theorem

↓

Compute Probability of each Class

↓

Choose Highest Probability

↓

Prediction
"""

"""
===========================================================================
CLASSIFICATION EXAMPLES
===========================================================================

Email

↓

Spam

or

Not Spam

------------------------------------------

Message

↓

Positive

Negative

Neutral

------------------------------------------

Patient

↓

Cancer

Healthy

------------------------------------------

News

↓

Sports

Politics

Technology

Business
"""

"""
===========================================================================
WHEN TO USE NAIVE BAYES?
===========================================================================

Use Naive Bayes when

- Dataset is Small
- Features are Independent
- Text Classification Problems
- Email Spam Detection
- Document Classification

Avoid when

- Features are Highly Dependent
- Complex Relationships Exist
"""

"""
===========================================================================
ADVANTAGES
===========================================================================

- Simple and Easy to Understand.
- Very Fast Training.
- Fast Prediction.
- Works Well for Text Data.
- Handles High-Dimensional Data.
- Performs Well on Small Datasets.
"""

"""
===========================================================================
DISADVANTAGES
===========================================================================

- Assumes Feature Independence.
- Performance Decreases if Features are Highly Correlated.
- Cannot Learn Complex Relationships.
- Zero Probability Problem can Occur.
"""

"""
===========================================================================
REAL-WORLD APPLICATIONS
===========================================================================

- Email Spam Detection
- Sentiment Analysis
- News Classification
- Language Detection
- Fake News Detection
- Document Classification
- Medical Diagnosis
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Choose the Correct Naive Bayes Variant.
- Clean Data Properly.
- Use TF-IDF for Text Data.
- Handle Missing Values.
- Compare Different Variants.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Ignoring Feature Independence Assumption.
- Choosing the Wrong Variant.
- Not Cleaning Text Data.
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

Probability

↓

Bayes Theorem

↓

Highest Probability

↓

Prediction
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Naive Bayes?

2. Why is it called Naive Bayes?

3. Why is Naive Bayes fast?

4. What assumption does Naive Bayes make?

5. Is Naive Bayes supervised or unsupervised?

6. Where is Naive Bayes used?

7. What are the advantages of Naive Bayes?

8. What are its disadvantages?

9. Why is Naive Bayes popular for NLP?

10. What types of Naive Bayes are available?

===========================================================================
"""