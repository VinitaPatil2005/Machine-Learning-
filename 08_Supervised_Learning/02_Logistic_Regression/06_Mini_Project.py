"""
===========================================================================
            LOGISTIC REGRESSION - MINI PROJECT
===========================================================================

Author : Vinita Patil

Project : Breast Cancer Prediction

Topics Covered

- Load Dataset
- Data Inspection
- Train Test Split
- Feature Scaling
- Model Training
- Predictions
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Business Insights

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)
df = data.frame

print("="*80)
print("BREAST CANCER PREDICTION USING LOGISTIC REGRESSION")
print("="*80)
print()

print(df.head())
print()
print("Shape :", df.shape)
print()
print("Missing Values")
print(df.isnull().sum())
print()

# ==========================================================================
# Features and Target
# ==========================================================================

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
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
# Model Training
# ==========================================================================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(results.head())
print()

# ==========================================================================
# Evaluation
# ==========================================================================

print("Accuracy :", round(accuracy_score(y_test,y_pred),4))
print("Precision:", round(precision_score(y_test,y_pred),4))
print("Recall   :", round(recall_score(y_test,y_pred),4))
print("F1 Score :", round(f1_score(y_test,y_pred),4))
print("ROC AUC  :", round(roc_auc_score(y_test,y_prob),4))
print()

# ==========================================================================
# Confusion Matrix
# ==========================================================================

cm = confusion_matrix(y_test,y_pred)

ConfusionMatrixDisplay(confusion_matrix=cm).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ==========================================================================
# ROC Curve
# ==========================================================================

fpr,tpr,_ = roc_curve(y_test,y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr,tpr,label="ROC Curve")
plt.plot([0,1],[0,1],"--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]
new_scaled = scaler.transform(new_samples)

pred = model.predict(new_scaled)
prob = model.predict_proba(new_scaled)

print("Predictions for New Samples")
print(pred)
print()

print("Prediction Probabilities")
print(prob)
print()

# ==========================================================================
# Business Insights
# ==========================================================================

print("="*80)
print("BUSINESS INSIGHTS")
print("="*80)

insights = [
    "Early prediction can assist doctors in diagnosis.",
    "Probability scores help estimate prediction confidence.",
    "False negatives should be minimized in healthcare.",
    "Feature scaling improves Logistic Regression performance.",
    "Model should support clinical decisions, not replace them."
]

for i, insight in enumerate(insights,1):
    print(f"{i}. {insight}")

"""
===========================================================================
CONCLUSION

This project demonstrated an end-to-end binary classification
workflow using Logistic Regression on the Breast Cancer dataset.

Steps Covered

- Data Loading
- Feature Scaling
- Model Training
- Prediction
- Evaluation
- ROC Analysis
- Business Insights

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES

- Scale numerical features.
- Use stratified train-test split.
- Evaluate with multiple metrics.
- Check ROC AUC and confusion matrix.
- Tune hyperparameters before deployment.
"""

"""
===========================================================================
ERRORS

1. Ignoring feature scaling.
2. Using accuracy alone.
3. Ignoring false negatives.
4. Training on complete dataset.
5. Skipping probability analysis.
"""

"""
===========================================================================
INTERVIEW QUESTIONS

1. Why use Logistic Regression for this dataset?
2. Why is feature scaling important?
3. What does ROC AUC represent?
4. Why use a confusion matrix?
5. Which metric is most important in medical diagnosis?
"""
