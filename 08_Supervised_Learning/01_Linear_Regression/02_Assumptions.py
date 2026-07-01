"""
===========================================================================
                LINEAR REGRESSION ASSUMPTIONS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Why Assumptions Matter
- Linearity
- Independence of Errors
- Homoscedasticity
- Normality of Residuals
- No Multicollinearity
- Residual Analysis

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("../datasets/Salary_Data.csv")

print("="*80)
print("            LINEAR REGRESSION ASSUMPTIONS")
print("="*80)
print()

X = df[["YearsExperience"]]
y = df["Salary"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = LinearRegression()
model.fit(X_train,y_train)

pred = model.predict(X_test)
residuals = y_test - pred

"""
===========================================================================
WHY ASSUMPTIONS?
===========================================================================

Linear Regression works best when its assumptions are
approximately satisfied. Violating assumptions may
reduce prediction quality and make interpretation unreliable.
"""

"""
===========================================================================
1. LINEARITY
===========================================================================

The relationship between input and target should be linear.
"""

plt.figure(figsize=(7,5))
sns.scatterplot(data=df,x="YearsExperience",y="Salary")
plt.title("Linearity Check")
plt.tight_layout()
plt.show()

"""
===========================================================================
2. INDEPENDENCE OF ERRORS
===========================================================================

Residuals should be independent of each other.

Commonly checked using the Durbin-Watson statistic.
(Time-series datasets)
"""

"""
===========================================================================
3. HOMOSCEDASTICITY
===========================================================================

Residuals should have constant variance.
"""

plt.figure(figsize=(7,5))
plt.scatter(pred,residuals)
plt.axhline(0,color="red",linestyle="--")
plt.xlabel("Predicted Salary")
plt.ylabel("Residuals")
plt.title("Residuals vs Predictions")
plt.tight_layout()
plt.show()

"""
===========================================================================
4. NORMALITY OF RESIDUALS
===========================================================================

Residuals should approximately follow a normal distribution.
"""

plt.figure(figsize=(7,5))
sns.histplot(residuals,kde=True)
plt.title("Residual Distribution")
plt.tight_layout()
plt.show()

"""
===========================================================================
5. NO MULTICOLLINEARITY
===========================================================================

Independent variables should not be highly correlated.

Common detection methods

- Correlation Matrix
- Variance Inflation Factor (VIF)

For Simple Linear Regression this assumption is
automatically satisfied because there is only one feature.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Check assumptions before interpreting results.
- Investigate residual plots.
- Remove or transform influential outliers.
- Use VIF for multiple regression.
- Consider transformations if assumptions fail.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Ignoring assumption checks.
2. Using Linear Regression on non-linear relationships.
3. Ignoring heteroscedasticity.
4. Ignoring multicollinearity.
5. Assuming perfect normality is always required.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Linearity
↓
Straight Line

Independence
↓
Independent Errors

Homoscedasticity
↓
Equal Variance

Normality
↓
Bell Curve

Multicollinearity
↓
Low Feature Correlation
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why are assumptions important?
2. What is linearity?
3. What is homoscedasticity?
4. What are residuals?
5. How do you check normality?
6. What is multicollinearity?
7. What is VIF?
8. Why is independence important?
9. Which assumption is automatically satisfied in simple regression?
10. What happens if assumptions are violated?
"""
