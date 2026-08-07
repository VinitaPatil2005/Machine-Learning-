# Random Forest - Quick Revision Notes

---

# What is Random Forest?

A Supervised Machine Learning algorithm based on

- Ensemble Learning
- Bagging
- Multiple Decision Trees

Used for

- Classification
- Regression

---

# Workflow

```text
Dataset
      ↓
Bootstrap Sampling
      ↓
Multiple Decision Trees
      ↓
Random Feature Selection
      ↓
Majority Voting / Average
      ↓
Prediction
```

---

# Ensemble Learning

Many Weak Learners

↓

One Strong Learner

---

# Bagging

Bagging

↓

Bootstrap Aggregating

Purpose

↓

Reduce Variance

↓

Reduce Overfitting

---

# Bootstrap Sampling

Sampling

↓

With Replacement

Example

```text
Original

1 2 3 4 5

Bootstrap

2 4 4 5 1
```

---

# Out Of Bag (OOB)

Samples not selected

↓

Validation Data

Enable using

```python
oob_score=True
```

---

# Random Feature Selection

Instead of using

All Features

↓

Random Forest selects

Random Features

for each split.

---

# Feature Importance

Higher Importance

↓

More Useful Feature

Useful for

- Feature Selection
- Explainability

---

# Hyperparameters

```python
n_estimators

criterion

max_depth

max_features

min_samples_split

min_samples_leaf

bootstrap

oob_score
```

---

# Advantages

- High Accuracy
- Less Overfitting
- Handles Large Data
- Robust Model
- Feature Importance

---

# Disadvantages

- Slow Training
- High Memory Usage
- Less Interpretable

---

# Applications

- Disease Prediction
- Fraud Detection
- Customer Churn
- Credit Risk
- Recommendation Systems

---

# Common Errors

- Using very few trees
- Ignoring OOB Score
- Ignoring Feature Importance
- Using default hyperparameters
- Evaluating only training accuracy

---

# Interview Questions

1. What is Random Forest?
2. What is Ensemble Learning?
3. What is Bagging?
4. What is Bootstrap Sampling?
5. What is OOB Score?
6. Difference between Bagging and Boosting?
7. Why is Random Forest better than Decision Tree?
8. What is Feature Importance?
9. Why use many trees?
10. Which Random Forest hyperparameters are most important?

---

# Revision Flow

```text
Introduction
      ↓
Bagging
      ↓
Bootstrap Sampling
      ↓
OOB Score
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

- Random Forest is an Ensemble Learning algorithm.
- Uses Bagging and Bootstrap Sampling.
- Uses Random Feature Selection.
- Reduces overfitting.
- OOB Score provides internal validation.
- Feature Importance explains model decisions.