# K-Nearest Neighbors (KNN) - Quick Revision Notes

---

# What is KNN?

A Supervised Machine Learning algorithm that predicts the output based on the K nearest neighbors.

Used for

- Classification
- Regression

---

# Types

## KNN Classification

Predicts Categories

Example

Spam / Not Spam

---

## KNN Regression

Predicts Continuous Values

Example

House Price

---

# Working

```text
Dataset
    ↓
Choose K
    ↓
Calculate Distance
    ↓
Find K Nearest Neighbors
    ↓
Majority Voting / Average
    ↓
Prediction
```

---

# Distance Metrics

## Euclidean Distance

Straight Line Distance

---

## Manhattan Distance

City Block Distance

---

## Minkowski Distance

General Formula

---

## Hamming Distance

Binary Data

---

# Choosing K

Small K

↓

Overfitting

---

Large K

↓

Underfitting

---

Recommended

```text
3
5
7
9
```

---

# Feature Scaling

Always Recommended

```python
StandardScaler()
```

---

# Hyperparameters

```python
n_neighbors

weights

algorithm

metric

leaf_size

p
```

---

# Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

---

# Applications

- Disease Prediction
- Recommendation Systems
- Fraud Detection
- Image Classification
- Customer Segmentation

---

# Common Errors

- Ignoring Feature Scaling
- Choosing K randomly
- Using only Accuracy
- Ignoring class imbalance
- Using irrelevant features

---

# Interview Questions

1. What is KNN?
2. Why is KNN called Lazy Learning?
3. Why is Feature Scaling important?
4. What is Euclidean Distance?
5. Difference between Euclidean and Manhattan Distance?
6. What is the Curse of Dimensionality?
7. How do you choose K?
8. What happens if K is too small?
9. What happens if K is too large?
10. Can KNN perform Regression?

---

# Revision Flow

```text
Introduction
      ↓
Distance Metrics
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

- KNN is a distance-based algorithm.
- Always scale numerical features.
- Select K carefully.
- Use multiple evaluation metrics.
- Compare different distance metrics for better performance.