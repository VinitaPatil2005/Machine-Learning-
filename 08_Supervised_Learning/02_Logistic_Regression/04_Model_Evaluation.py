"""
===========================================================================
            LOGISTIC REGRESSION - MODEL EVALUATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Topics Covered

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC Score
- Classification Report
- ROC Curve

===========================================================================
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)
df = data.frame

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("=" * 80)
print("          LOGISTIC REGRESSION MODEL EVALUATION")
print("=" * 80)
print()

print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print()

print("Classification Report")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.3f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

"""
===========================================================================
METRIC INTERPRETATION
===========================================================================

Accuracy
↓
Overall Correct Predictions

Precision
↓
Correct Positive Predictions

Recall
↓
Actual Positives Found

F1 Score
↓
Balance of Precision & Recall

ROC AUC
↓
Higher is Better
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Evaluate on test data.
- Do not rely only on accuracy.
- Use ROC AUC for binary classification.
- Inspect confusion matrix.
- Compare multiple metrics.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Evaluating only on training data.
2. Ignoring class imbalance.
3. Using only accuracy.
4. Ignoring false positives and false negatives.
5. Skipping ROC analysis.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Accuracy
↓

Precision
↓

Recall
↓

F1 Score
↓

ROC AUC
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is a Confusion Matrix?
2. What is Accuracy?
3. Difference between Precision and Recall?
4. What is F1 Score?
5. What is ROC Curve?
6. What is AUC?
7. Why isn't Accuracy always enough?
8. When should Recall be prioritized?
9. When should Precision be prioritized?
10. Which metric is best for imbalanced data?
"""
