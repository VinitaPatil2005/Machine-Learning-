# Naive Bayes - Quick Revision Notes

---

# What is Naive Bayes?

Naive Bayes is a Supervised Machine Learning algorithm based on

- Bayes Theorem
- Probability

Main Objective

- Calculate Posterior Probability
- Select the Class with Highest Probability

---

# Workflow

```text
Dataset
      ↓
Probability
      ↓
Bayes Theorem
      ↓
Posterior Probability
      ↓
Prediction
```

---

# Bayes Theorem

Formula

```text
           P(B|A) × P(A)
P(A|B) = -----------------
              P(B)
```

Where

- P(A|B) → Posterior Probability
- P(B|A) → Likelihood
- P(A) → Prior Probability
- P(B) → Evidence

---

# Prior Probability

- Initial Probability before observing data.

Example

Spam Emails

20 out of 100

Prior

20 / 100 = 0.20

---

# Likelihood

- Probability of observing the feature given the class.

Example

Probability of the word **Free** appearing in Spam Emails.

---

# Posterior Probability

- Final Probability after observing evidence.

Naive Bayes predicts the class with the highest Posterior Probability.

---

# Conditional Probability

Probability of Event A

given

Event B has already occurred.

Notation

```text
P(A|B)
```

---

# Feature Independence

Naive Bayes assumes

- Every Feature is Independent of every other Feature.

This assumption makes the algorithm

- Fast
- Simple
- Efficient

---

# Naive Bayes Variants

### GaussianNB

- Continuous Numerical Data

Examples

- Height
- Weight
- Age
- Salary

---

### MultinomialNB

- Count Data

Examples

- Word Counts
- Text Classification
- Spam Detection

---

### BernoulliNB

- Binary Features

Examples

- Present / Absent
- Yes / No
- True / False

---

### ComplementNB

- Imbalanced Text Data

---

# Which Variant Should You Use?

Continuous Data

- GaussianNB

Count Data

- MultinomialNB

Binary Data

- BernoulliNB

Imbalanced Text Data

- ComplementNB

---

# Hyperparameters

```python
var_smoothing

alpha

fit_prior

class_prior

binarize
```

---

# Zero Probability Problem

If a feature never appears during training,

Probability becomes

```text
0
```

Solution

- Laplace Smoothing
- Alpha Parameter

---

# Advantages

- Fast
- Simple
- Works Well for NLP
- High-Dimensional Data
- Small Training Data

---

# Disadvantages

- Assumes Feature Independence
- Cannot Learn Complex Relationships
- Performance Drops for Correlated Features

---

# Applications

- Spam Detection
- Sentiment Analysis
- Fake News Detection
- Email Classification
- Medical Diagnosis
- Language Detection

---

# Common Mistakes

- Choosing the Wrong Variant
- Ignoring Text Cleaning
- Ignoring Laplace Smoothing
- Using GaussianNB for Text Data
- Evaluating only Training Accuracy

---

# Interview Questions

1. What is Bayes Theorem?
2. Why is it called Naive Bayes?
3. What is Prior Probability?
4. What is Posterior Probability?
5. What is Likelihood?
6. What is Conditional Probability?
7. Difference between GaussianNB and MultinomialNB?
8. Which Naive Bayes variant is used for Spam Detection?
9. What is the Zero Probability Problem?
10. What is Laplace Smoothing?

---

# Revision Flow

```text
Introduction
      ↓
Bayes Theorem
      ↓
Prior
      ↓
Likelihood
      ↓
Posterior
      ↓
Variants
      ↓
Implementation
      ↓
Evaluation
      ↓
Hyperparameters
      ↓
Mini Project
```

---

# Remember

- Naive Bayes is Probability Based.
- Uses Bayes Theorem.
- Assumes Feature Independence.
- GaussianNB → Continuous Data.
- MultinomialNB → Text Classification.
- BernoulliNB → Binary Features.
- ComplementNB → Imbalanced NLP Data.
- Alpha solves the Zero Probability Problem.