"""
===========================================================================
                NAIVE BAYES - BAYES THEOREM & TYPES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Bayes Theorem
- Prior Probability
- Likelihood
- Posterior Probability
- Evidence
- Conditional Probability
- Feature Independence
- Gaussian Naive Bayes
- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Complement Naive Bayes
- Choosing the Right Variant

===========================================================================
"""

import matplotlib.pyplot as plt

print("=" * 80)
print("            NAIVE BAYES - BAYES THEOREM & TYPES")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS BAYES THEOREM?
===========================================================================

Bayes Theorem calculates the probability of an event
based on prior knowledge.

Formula

                P(B|A) × P(A)
P(A|B) = -----------------------------
                   P(B)

Where

P(A|B)

- Posterior Probability

P(B|A)

- Likelihood

P(A)

- Prior Probability

P(B)

- Evidence
"""

"""
===========================================================================
PRIOR PROBABILITY
===========================================================================

Prior Probability means

- Initial Probability before observing data.

Example

Suppose

100 Emails

20 Spam

80 Not Spam

Prior Probability

Spam

20 / 100 = 0.20

Not Spam

80 / 100 = 0.80
"""

"""
===========================================================================
LIKELIHOOD
===========================================================================

Likelihood means

- Probability of observing the feature
  given the class.

Example

Among Spam Emails

18 contain the word "Free"

Likelihood

18 / 20 = 0.90

Meaning

90% of Spam Emails
contain the word "Free".
"""

"""
===========================================================================
POSTERIOR PROBABILITY
===========================================================================

Posterior Probability means

- Final Probability after observing data.

Naive Bayes computes Posterior Probability
for every class.

The class with the

Highest Posterior Probability

↓

Predicted Class
"""

"""
===========================================================================
EVIDENCE
===========================================================================

Evidence means

- Probability of observing the feature.

Example

Suppose

30 Emails contain the word "Free"

Evidence

30 / 100 = 0.30

Evidence acts as the denominator
in Bayes Theorem.
"""

"""
===========================================================================
CONDITIONAL PROBABILITY
===========================================================================

Conditional Probability means

Probability of Event A

given

Event B has already occurred.

Notation

P(A|B)

Example

Probability of Spam

given

Email contains "Offer"
"""

"""
===========================================================================
FEATURE INDEPENDENCE
===========================================================================

Naive Bayes assumes

- Every Feature is Independent
  of every other Feature.

Example

Features

- Free
- Offer
- Money

Naive Bayes assumes

each feature contributes
independently.

This assumption makes the
algorithm very fast.
"""

"""
===========================================================================
GAUSSIAN NAIVE BAYES
===========================================================================

Used for

- Continuous Numerical Data

Examples

- Height
- Weight
- Age
- Salary
- Temperature

Scikit-Learn Class

GaussianNB()

Advantages

- Fast
- Simple
- Most Common Numerical Variant
"""

"""
===========================================================================
MULTINOMIAL NAIVE BAYES
===========================================================================

Used for

- Count Data

Examples

- Word Counts
- Document Frequency
- Text Classification

Scikit-Learn Class

MultinomialNB()

Applications

- Spam Detection
- Sentiment Analysis
- Document Classification
"""

"""
===========================================================================
BERNOULLI NAIVE BAYES
===========================================================================

Used for

Binary Features

Values

0

or

1

Examples

- Word Present
- Word Absent

Scikit-Learn Class

BernoulliNB()

Applications

- Binary Text Features
- Email Classification
"""

"""
===========================================================================
COMPLEMENT NAIVE BAYES
===========================================================================

Improved Version of

Multinomial Naive Bayes

Designed for

- Imbalanced Datasets

Scikit-Learn Class

ComplementNB()

Advantages

- Better Performance on
  Imbalanced Text Data.
"""

"""
===========================================================================
WHICH VARIANT SHOULD YOU USE?
===========================================================================

Continuous Data

- GaussianNB

------------------------------------------

Count Data

- MultinomialNB

------------------------------------------

Binary Data

- BernoulliNB

------------------------------------------

Imbalanced Text Data

- ComplementNB
"""

"""
===========================================================================
COMPARISON OF VARIANTS
===========================================================================

GaussianNB

- Continuous Features
- Numerical Data

------------------------------------------

MultinomialNB

- Count Features
- NLP
- Text Classification

------------------------------------------

BernoulliNB

- Binary Features

------------------------------------------

ComplementNB

- Imbalanced Text Data
"""

# ==========================================================================
# Simple Comparison Chart
# ==========================================================================

models = [

    "Gaussian",

    "Multinomial",

    "Bernoulli",

    "Complement"

]

usage = [

    95,

    90,

    80,

    88

]

plt.figure(figsize=(8,5))

plt.bar(

    models,

    usage

)

plt.title("Illustrative Usage of Naive Bayes Variants")

plt.xlabel("Variant")

plt.ylabel("Illustrative Usage")

plt.grid(axis="y")

plt.tight_layout()

plt.show()

"""
===========================================================================
ZERO PROBABILITY PROBLEM
===========================================================================

Suppose

A word never appeared

during training.

Probability becomes

0

Entire Prediction becomes

0

Solution

- Laplace Smoothing

Scikit-Learn

alpha parameter
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Choose the Correct Variant.
- Clean Data Properly.
- Use TF-IDF for NLP Problems.
- Apply Laplace Smoothing.
- Compare Multiple Variants.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Choosing the Wrong Variant.
- Ignoring Feature Independence.
- Ignoring Zero Probability Problem.
- Using GaussianNB for Text Counts.
- Evaluating only Training Accuracy.
"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Prior

↓

Likelihood

↓

Evidence

↓

Posterior

↓

Prediction
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Bayes Theorem?

2. What is Prior Probability?

3. What is Likelihood?

4. What is Posterior Probability?

5. What is Evidence?

6. What is Conditional Probability?

7. Why is it called Naive Bayes?

8. Difference between GaussianNB and MultinomialNB?

9. When should BernoulliNB be used?

10. What is the Zero Probability Problem?

11. What is Laplace Smoothing?

12. Which Naive Bayes variant is best for Spam Detection?

===========================================================================
"""