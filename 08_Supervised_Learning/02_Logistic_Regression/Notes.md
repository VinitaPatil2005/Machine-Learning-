# Logistic Regression - Quick Revision Notes

---

# What is Logistic Regression?

A Supervised Machine Learning algorithm used for **classification** problems.

It predicts probabilities between **0 and 1**.

---

# Output

Probability

↓

Class Label

---

# Types

## Binary Logistic Regression

Two Classes

Example

Spam / Not Spam

---

## Multiclass Logistic Regression

More than Two Classes

Example

Cat / Dog / Horse

---

## Ordinal Logistic Regression

Ordered Classes

Example

Low / Medium / High

---

# Sigmoid Function

```text
          1
P = ---------------
     1 + e^(-z)
```

Output Range

0 → 1

---

# Decision Boundary

Default

```text
0.5
```

Probability ≥ 0.5

↓

Class 1

Probability < 0.5

↓

Class 0

---

# Workflow

```text
Dataset
    ↓
Scaling
    ↓
Train-Test Split
    ↓
Training
    ↓
Prediction
    ↓
Evaluation
```

---

# Important Functions

```python
model.fit()

model.predict()

model.predict_proba()
```

---

# Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

---

# Hyperparameters

```python
penalty

C

solver

max_iter

class_weight
```

---

# Feature Scaling

Recommended

```python
StandardScaler()
```

---

# Applications

- Disease Prediction
- Fraud Detection
- Spam Detection
- Customer Churn
- Loan Approval

---

# Common Errors

- Ignoring scaling
- Using only Accuracy
- Ignoring class imbalance
- Not tuning C
- Ignoring ROC AUC

---

# Interview Questions

1. What is Logistic Regression?
2. Why is it called Regression?
3. What is the Sigmoid Function?
4. What is a Decision Boundary?
5. Difference between Accuracy and Precision?
6. What is Recall?
7. What is ROC AUC?
8. Why is Feature Scaling important?
9. What does predict_proba() return?
10. Difference between Linear and Logistic Regression?

---

# Revision Flow

```text
Introduction
      ↓
Sigmoid Function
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

- Logistic Regression is used for classification.
- Output is probability.
- Scale features before training.
- Use multiple evaluation metrics.
- ROC AUC is an important metric for binary classification.