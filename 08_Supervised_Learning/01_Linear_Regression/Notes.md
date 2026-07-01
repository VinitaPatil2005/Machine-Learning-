# Linear Regression - Quick Revision Notes

---

# What is Linear Regression?

A Supervised Machine Learning algorithm used to predict continuous numerical values by fitting the best straight line through the data.

---

# Types

## Simple Linear Regression

One Independent Variable

Example

Years of Experience → Salary

---

## Multiple Linear Regression

Multiple Independent Variables

Example

Area + Bedrooms + Age → House Price

---

# Regression vs Classification

Regression

- Continuous Output

Examples

- Salary
- House Price
- Sales

---

Classification

- Categorical Output

Examples

- Spam
- Diabetes
- Fraud

---

# Workflow

```text
Dataset
    ↓
Cleaning
    ↓
EDA
    ↓
Feature Engineering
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

# Assumptions

- Linearity
- Independence
- Homoscedasticity
- Normality
- No Multicollinearity

---

# Model

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train,y_train)

prediction = model.predict(X_test)
```

---

# Important Attributes

```python
model.coef_

model.intercept_
```

---

# Evaluation Metrics

## MAE

Average Absolute Error

↓

Lower is Better

---

## MSE

Average Squared Error

↓

Lower is Better

---

## RMSE

Square Root of MSE

↓

Original Unit

---

## R² Score

Model Fit

↓

Closer to 1 is Better

---

## Adjusted R²

Used mainly for Multiple Linear Regression

---

# Regularization

## Ridge

L2 Penalty

---

## Lasso

L1 Penalty

Feature Selection

---

## ElasticNet

L1 + L2

---

# Overfitting

High Training Accuracy

Low Testing Accuracy

---

# Underfitting

Low Training Accuracy

Low Testing Accuracy

---

# Important Libraries

```python
LinearRegression

Ridge

Lasso

ElasticNet

train_test_split

mean_absolute_error

mean_squared_error

r2_score
```

---

# Common Errors

- Ignoring assumptions
- Ignoring residual analysis
- Training on the entire dataset
- Data leakage
- Evaluating only on training data
- Using Linear Regression for classification

---

# Interview Questions

1. What is Linear Regression?
2. Difference between Regression and Classification?
3. What are the assumptions?
4. What is the coefficient?
5. What is the intercept?
6. What is MAE?
7. What is RMSE?
8. What is R² Score?
9. Difference between Ridge and Lasso?
10. What is Regularization?

---

# Revision Flow

```text
Introduction
      ↓
Assumptions
      ↓
Implementation
      ↓
Evaluation
      ↓
Regularization
      ↓
Mini Project
```

---

# Remember

- Linear Regression predicts continuous values.
- Check assumptions before interpreting the model.
- Use multiple evaluation metrics.
- Regularization helps reduce overfitting.
- Evaluate the model on unseen data.