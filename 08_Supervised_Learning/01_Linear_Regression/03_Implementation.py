"""
===========================================================================
                LINEAR REGRESSION IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Build Linear Regression Model
- Train Model
- Make Predictions
- Coefficient
- Intercept
- Regression Equation
- Predict New Values

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv("../datasets/Salary_Data.csv")

print("="*80)
print("            LINEAR REGRESSION IMPLEMENTATION")
print("="*80)
print()

print(df.head())
print()

# ==========================================================================
# Features and Target
# ==========================================================================

X = df[["YearsExperience"]]
y = df["Salary"]

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)
print()

# ==========================================================================
# Build Model
# ==========================================================================

model = LinearRegression()

# ==========================================================================
# Train Model
# ==========================================================================

model.fit(X_train, y_train)

print("Model Trained Successfully")
print()

# ==========================================================================
# Model Parameters
# ==========================================================================

print("Coefficient (Slope) :", model.coef_[0])
print("Intercept :", model.intercept_)
print()

print("Regression Equation")
print(f"Salary = {model.intercept_:.2f} + ({model.coef_[0]:.2f} × YearsExperience)")
print()

# ==========================================================================
# Predictions
# ==========================================================================

predictions = model.predict(X_test)

results = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": predictions
})

print(results.head())
print()

# ==========================================================================
# Predict New Data
# ==========================================================================

new_data = pd.DataFrame({
    "YearsExperience":[2,5,8,10]
})

new_prediction = model.predict(new_data)

prediction_df = new_data.copy()
prediction_df["Predicted Salary"] = new_prediction

print("Prediction for New Employees")
print(prediction_df)
print()

# ==========================================================================
# Regression Line
# ==========================================================================

plt.figure(figsize=(7,5))

plt.scatter(
    X,
    y,
    label="Actual Data"
)

plt.plot(
    X,
    model.predict(X),
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Linear Regression Best Fit Line")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset
↓

Train Test Split

↓

Model Creation

↓

fit()

↓

predict()

↓

Evaluation
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Separate features and target correctly.
- Perform Train-Test Split before training.
- Fit the model only on training data.
- Predict using unseen data.
- Visualize the regression line.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not train on the entire dataset.
2. Do not use target column as a feature.
3. Avoid data leakage.
4. Always evaluate on test data.
5. Check assumptions before deployment.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

LinearRegression()
↓

fit()

↓

predict()

↓

coef_

↓

intercept_
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. How do you implement Linear Regression in Scikit-learn?
2. What is fit()?
3. What is predict()?
4. What is the coefficient?
5. What is the intercept?
6. What is the regression equation?
7. Why perform Train-Test Split?
8. Why should the model be trained only on training data?
9. What does the regression line represent?
10. How do you predict new values?
"""
