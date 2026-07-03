"""
===========================================================================
            LOGISTIC REGRESSION - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Topics Covered

- Load Dataset
- Train Test Split
- Build Logistic Regression Model
- Train Model
- Predict Classes
- Predict Probabilities
- Coefficients
- Intercept
- Predict New Samples

===========================================================================
"""

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)
df = data.frame

print("=" * 80)
print("            LOGISTIC REGRESSION IMPLEMENTATION")
print("=" * 80)
print()

print(df.head())
print()

# ==========================================================================
# Features and Target
# ==========================================================================

X = df.drop("target", axis=1)
y = df["target"]

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================================================
# Build Model
# ==========================================================================

model = LogisticRegression(max_iter=1000)

# ==========================================================================
# Train Model
# ==========================================================================

model.fit(X_train, y_train)

print("Model Trained Successfully")
print()

# ==========================================================================
# Model Parameters
# ==========================================================================

print("Intercept")
print(model.intercept_)
print()

print("First 10 Coefficients")
print(model.coef_[0][:10])
print()

# ==========================================================================
# Predict Classes
# ==========================================================================

predictions = model.predict(X_test)

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print(results.head())
print()

# ==========================================================================
# Predict Probabilities
# ==========================================================================

probabilities = model.predict_proba(X_test)

print("First Five Prediction Probabilities")
print(probabilities[:5])
print()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:3]

new_samples_scaled = scaler.transform(new_samples)

new_predictions = model.predict(new_samples_scaled)

new_probabilities = model.predict_proba(new_samples_scaled)

print("Predictions for New Samples")
print(new_predictions)
print()

print("Prediction Probabilities")
print(new_probabilities)
print()

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset
↓

Train Test Split
↓

Scaling
↓

LogisticRegression()

↓

fit()

↓

predict()

↓

predict_proba()
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale numerical features.
- Use stratified train-test split.
- Increase max_iter if convergence warning appears.
- Check probability predictions.
- Evaluate using multiple classification metrics.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Skipping feature scaling.
2. Ignoring class imbalance.
3. Using predict() when probabilities are required.
4. Training on the complete dataset.
5. Ignoring convergence warnings.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

LogisticRegression()
↓

fit()

↓

predict()

↓

predict_proba()

↓

coef_

↓

intercept_
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. How do you implement Logistic Regression?
2. Why use StandardScaler?
3. What does predict() return?
4. What does predict_proba() return?
5. What is the intercept?
6. What are coefficients?
7. Why increase max_iter?
8. Why use stratified sampling?
9. Can Logistic Regression predict probabilities?
10. Why scale numerical features?
"""
