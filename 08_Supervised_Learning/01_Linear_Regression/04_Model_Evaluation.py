"""
===========================================================================
                LINEAR REGRESSION MODEL EVALUATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Model Evaluation?
- MAE
- MSE
- RMSE
- R² Score
- Adjusted R² Score
- Residuals
- Actual vs Predicted Plot
- Residual Plot
- Error Distribution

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

X = df[["YearsExperience"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=" * 80)
print("            LINEAR REGRESSION MODEL EVALUATION")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS MODEL EVALUATION?
===========================================================================

Model Evaluation measures how well a trained model
predicts unseen data.

Lower Error

↓

Better Model

Higher R²

↓

Better Fit
"""

# ==========================================================================
# Evaluation Metrics
# ==========================================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]

adjusted_r2 = 1 - ((1-r2)*(n-1)/(n-p-1))

print(f"MAE          : {mae:.2f}")
print(f"MSE          : {mse:.2f}")
print(f"RMSE         : {rmse:.2f}")
print(f"R² Score     : {r2:.4f}")
print(f"Adjusted R²  : {adjusted_r2:.4f}")

print()

"""
===========================================================================
RESIDUALS
===========================================================================

Residual = Actual − Predicted

Good models produce residuals that are randomly
distributed around zero.
"""

residuals = y_test - y_pred

# ==========================================================================
# Actual vs Predicted
# ==========================================================================

plt.figure(figsize=(7,5))

plt.scatter(y_test, y_pred)

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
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

plt.figure(figsize=(7,5))

plt.scatter(y_pred, residuals)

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
# Residual Distribution
# ==========================================================================

plt.figure(figsize=(7,5))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Residual Distribution")
plt.tight_layout()
plt.show()

# ==========================================================================
# Prediction Table
# ==========================================================================

results = pd.DataFrame({

    "Actual": y_test.values,
    "Predicted": y_pred,
    "Residual": residuals.values

})

print(results.head())

print()

"""
===========================================================================
HOW TO INTERPRET METRICS?
===========================================================================

MAE

↓

Lower is Better

------------------------------------------

MSE

↓

Lower is Better

------------------------------------------

RMSE

↓

Lower is Better

------------------------------------------

R² Score

↓

Closer to 1 is Better

------------------------------------------

Adjusted R²

↓

Used for Multiple Linear Regression
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Evaluate only on test data.
- Use multiple evaluation metrics.
- Inspect residual plots.
- Compare multiple models.
- Do not rely only on R² Score.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Evaluating on training data only.
2. Ignoring residual analysis.
3. Comparing models using one metric only.
4. Assuming high R² always means a good model.
5. Ignoring outliers.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

MAE
↓
Average Error

MSE
↓
Squared Error

RMSE
↓
Original Unit

R²
↓
Model Fit

Residual
↓
Actual − Predicted
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Model Evaluation?
2. What is MAE?
3. What is MSE?
4. What is RMSE?
5. What is R² Score?
6. What is Adjusted R²?
7. What are Residuals?
8. Why inspect a residual plot?
9. Which metric is in the original unit?
10. Why should evaluation be performed on test data?
"""
