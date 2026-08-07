# Decision Tree - Quick Revision Notes

---

# What is Decision Tree?

A Supervised Machine Learning algorithm used for

- Classification
- Regression

It predicts by following decision rules from the Root Node to a Leaf Node.

---

# Tree Terminology

Root Node

↓

Starting Node

---

Internal Node

↓

Decision Node

---

Leaf Node

↓

Final Prediction

---

Branch

↓

Connection between Nodes

---

Depth

↓

Number of Levels

---

# Workflow

```text
Dataset
    ↓
Choose Best Feature
    ↓
Split Dataset
    ↓
Repeat
    ↓
Leaf Node
    ↓
Prediction
```

---

# Entropy

Measures impurity.

Formula

```text
Entropy = -Σ Pi log₂(Pi)
```

Pure Node

↓

Entropy = 0

---

# Information Gain

Measures reduction in impurity.

Formula

```text
Information Gain

=

Parent Entropy

-

Weighted Child Entropy
```

Higher Information Gain

↓

Better Split

---

# Gini Index

Formula

```text
Gini = 1 - Σ(Pi²)
```

Lower Gini

↓

Better Split

---

# Entropy vs Gini

| Entropy | Gini |
|----------|-------|
| Uses Log | No Log |
| Slower | Faster |
| ID3 | CART |

---

# Hyperparameters

```python
criterion

max_depth

min_samples_split

min_samples_leaf

ccp_alpha
```

---

# Feature Importance

Shows how much each feature contributes to predictions.

Higher Importance

↓

More Useful Feature

---

# Pruning

## Pre-Pruning

Stops tree growth early.

---

## Post-Pruning

Removes unnecessary branches after training.

---

# Applications

- Disease Prediction
- Fraud Detection
- Customer Churn
- Loan Approval
- Credit Risk

---

# Common Errors

- Growing a deep tree
- Ignoring pruning
- Ignoring feature importance
- Evaluating only on training data
- Using default hyperparameters

---

# Interview Questions

1. What is a Decision Tree?
2. What is Entropy?
3. What is Information Gain?
4. What is Gini Index?
5. Difference between Gini and Entropy?
6. What is Pruning?
7. Why doesn't Decision Tree require feature scaling?
8. What is Feature Importance?
9. What is Overfitting?
10. Which algorithm uses Gini Index?

---

# Revision Flow

```text
Introduction
      ↓
Entropy
      ↓
Information Gain
      ↓
Gini Index
      ↓
Implementation
      ↓
Pruning
      ↓
Mini Project
```

---

# Remember

- Decision Trees are easy to interpret.
- Higher Information Gain gives a better split.
- Lower Gini is better.
- Use pruning to prevent overfitting.
- Feature Importance helps explain model decisions.