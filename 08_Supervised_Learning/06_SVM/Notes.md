# Support Vector Machine (SVM) - Quick Revision Notes

---

# What is SVM?

Support Vector Machine is a Supervised Machine Learning algorithm used for

- Classification
- Regression (SVR)

Main Objective

- Find the Best Hyperplane
- Maximize the Margin
- Improve Generalization

---

# Workflow

```text
Dataset
      ↓
Feature Scaling
      ↓
Choose Kernel
      ↓
Find Hyperplane
      ↓
Maximum Margin
      ↓
Prediction
```

---

# Hyperplane

A Hyperplane is the Decision Boundary that separates different classes.

For

- 2 Features → Line
- 3 Features → Plane
- More than 3 Features → Hyperplane

---

# Support Vectors

Support Vectors are

- Closest Data Points to the Hyperplane
- They determine the position of the Hyperplane
- Removing them changes the Decision Boundary

---

# Margin

Margin is the distance between

- Support Vectors
- Hyperplane

Larger Margin

- Better Generalization
- Better Prediction

---

# Hard Margin

Used when

- Data is perfectly separable

Characteristics

- No Misclassification
- Sensitive to Noise

---

# Soft Margin

Used when

- Data is not perfectly separable

Characteristics

- Allows Small Misclassification
- Better Generalization
- Used in Real-World Problems

---

# Kernel Trick

Kernel Trick maps data into a higher-dimensional space where linear separation becomes possible.

Common Kernels

- Linear
- Polynomial
- RBF
- Sigmoid

---

# Kernel Selection

Linear

- Linearly Separable Data

Polynomial

- Curved Decision Boundary

RBF

- Highly Nonlinear Data
- Most Popular

Sigmoid

- Neural Network Style Problems

---

# Hyperparameters

```python
kernel

C

gamma

degree

coef0

probability

shrinking

decision_function_shape
```

---

# Feature Scaling

Always use

```python
StandardScaler()
```

Why?

- Distance Based Algorithm
- Improves Accuracy
- Faster Training
- Better Decision Boundary

---

# Advantages

- High Accuracy
- Effective for High-Dimensional Data
- Works Well on Small and Medium Datasets
- Supports Linear and Nonlinear Classification

---

# Disadvantages

- Slow on Large Datasets
- Requires Feature Scaling
- Choosing the Right Kernel can be Difficult
- Less Interpretable

---

# Applications

- Cancer Detection
- Face Recognition
- Fraud Detection
- Spam Detection
- Sentiment Analysis
- Handwriting Recognition
- Bioinformatics

---

# Common Mistakes

- Ignoring Feature Scaling
- Choosing the Wrong Kernel
- Using Very Large C
- Using Very Large Gamma
- Evaluating only Training Accuracy

---

# Interview Questions

1. What is SVM?
2. What is a Hyperplane?
3. What are Support Vectors?
4. What is Margin?
5. Difference between Hard Margin and Soft Margin?
6. What is Kernel Trick?
7. Why is Feature Scaling important?
8. Difference between Linear and RBF Kernel?
9. What does the C parameter control?
10. What does Gamma control?

---

# Revision Flow

```text
Introduction
      ↓
Hyperplane
      ↓
Support Vectors
      ↓
Margin
      ↓
Kernel Trick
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

- SVM is a Distance-Based Algorithm.
- Always Scale Features.
- Hyperplane separates classes.
- Support Vectors determine the Hyperplane.
- Maximum Margin improves Generalization.
- RBF is the most commonly used Kernel.
- Tune C and Gamma for better performance.