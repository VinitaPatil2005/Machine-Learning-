"""
===========================================================================
            LINEAR REGRESSION MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project

Salary Prediction using Linear Regression

===========================================================================
Project Objectives

- Load Dataset
- Data Inspection
- Data Cleaning
- Exploratory Analysis
- Train-Test Split
- Train Linear Regression Model
- Evaluate Model
- Predict New Values
- Generate Business Insights

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv("../datasets/Salary_Data.csv")

print("=" * 80)
print("           SALARY PREDICTION USING LINEAR REGRESSION")
print("=" * 80)
print()

# ==========================================================================
# Data Inspection
# ==========================================================================

print("First Five Records")
print(df.head())
print()

print("Shape :", df.shape)
print()

print("Missing Values")
print(df.isnull().sum())
print()

print("Statistics")
print(df.describe())
print()

# ==========================================================================
# Visualization
# ==========================================================================

plt.figure(figsize=(7,5))
sns.scatterplot(data=df,x="YearsExperience",y="Salary")
plt.title("Experience vs Salary")
plt.tight_layout()
plt.show()

# ==========================================================================
# Prepare Data
# ==========================================================================

X = df[["YearsExperience"]]
y = df["Salary"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# ==========================================================================
# Model Training
# ==========================================================================

model = LinearRegression()
model.fit(X_train,y_train)

# ==========================================================================
# Prediction
# ==========================================================================

y_pred = model.predict(X_test)

# ==========================================================================
# Evaluation
# ==========================================================================

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)

print("Evaluation Metrics")
print("------------------")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")
print()

# ==========================================================================
# Prediction Table
# ==========================================================================

results = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": y_pred
})

print(results)
print()

# ==========================================================================
# Predict New Employees
# ==========================================================================

new_emp = pd.DataFrame({
    "YearsExperience":[1,3,5,8,10]
})

new_emp["Predicted Salary"] = model.predict(new_emp)

print("Predicted Salaries")
print(new_emp)
print()

# ==========================================================================
# Regression Line
# ==========================================================================

plt.figure(figsize=(7,5))

plt.scatter(X,y,label="Actual")

plt.plot(
    X,
    model.predict(X),
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================================================
# Actual vs Predicted
# ==========================================================================

plt.figure(figsize=(7,5))

plt.scatter(y_test,y_pred)

plt.plot(
    [y.min(),y.max()],
    [y.min(),y.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.show()

# ==========================================================================
# Residual Plot
# ==========================================================================

residuals = y_test - y_pred

plt.figure(figsize=(7,5))

plt.scatter(y_pred,residuals)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Salary")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()

# ==========================================================================
# Business Insights
# ==========================================================================

print("="*80)
print("BUSINESS INSIGHTS")
print("="*80)

insights = [
"Salary generally increases with experience.",
"Linear Regression captures the overall trend effectively.",
"The model performs well for interpolation.",
"Predictions should not be extrapolated far beyond the training range.",
"Experience is an important predictor of salary."
]

for i, insight in enumerate(insights, start=1):
    print(f"{i}. {insight}")

print()

"""
===========================================================================
PROJECT CONCLUSION
===========================================================================

This project demonstrates the complete workflow of
building a Linear Regression model:

- Load Dataset
- Explore Data
- Visualize Relationship
- Train Model
- Evaluate Performance
- Predict New Values
- Interpret Results

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Perform EDA before modeling.
- Evaluate on unseen data.
- Check model assumptions.
- Avoid extrapolation.
- Interpret predictions with domain knowledge.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Training on the entire dataset.
2. Ignoring residual analysis.
3. Ignoring assumptions.
4. Predicting far outside the training range.
5. Using Linear Regression for classification.
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Explain the complete Linear Regression workflow.
2. Why perform Train-Test Split?
3. Which evaluation metrics are used?
4. What is the regression line?
5. What are residuals?
6. Why should extrapolation be avoided?
7. What business insights can be derived?
8. What assumptions should be checked?
9. Why evaluate on test data?
10. Where is Linear Regression used in industry?
"""
