"""
===========================================================================
                K-NEAREST NEIGHBORS - MODEL EVALUATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report
- ROC Curve
- ROC AUC Score

===========================================================================
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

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

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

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

model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(
    X_train,
    y_train
)

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

# ==========================================================================
# Evaluation Metrics
# ==========================================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

auc = roc_auc_score(
    y_test,
    y_prob
)

print("="*80)
print("                 KNN MODEL EVALUATION")
print("="*80)
print()

print("Accuracy  :", round(accuracy,4))
print("Precision :", round(precision,4))
print("Recall    :", round(recall,4))
print("F1 Score  :", round(f1,4))
print("ROC AUC   :", round(auc,4))

print()

# ==========================================================================
# Classification Report
# ==========================================================================

print("Classification Report")

print()

print(classification_report(
    y_test,
    y_pred
))

# ==========================================================================
# Confusion Matrix
# ==========================================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

ConfusionMatrixDisplay(
    confusion_matrix=cm
).plot(
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.show()

# ==========================================================================
# ROC Curve
# ==========================================================================

fpr, tpr, threshold = roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(7,5))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc:.3f}"
)

plt.plot(
    [0,1],
    [0,1],
    linestyle="--"
)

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

------------------------------------------

Precision

↓

Correct Positive Predictions

------------------------------------------

Recall

↓

Actual Positives Identified

------------------------------------------

F1 Score

↓

Balance between Precision and Recall

------------------------------------------

ROC AUC

↓

Closer to 1 means Better Performance
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Evaluate on unseen data.
- Do not rely only on Accuracy.
- Analyze Confusion Matrix.
- Compare multiple metrics.
- Use ROC AUC for binary classification.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Evaluating only on training data.
2. Ignoring class imbalance.
3. Using only Accuracy.
4. Ignoring False Positives.
5. Ignoring False Negatives.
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

1. What is Accuracy?
2. What is Precision?
3. What is Recall?
4. What is F1 Score?
5. What is ROC Curve?
6. What is ROC AUC?
7. Why is Confusion Matrix important?
8. Why shouldn't Accuracy be used alone?
9. Which metric is best for imbalanced datasets?
10. Why use ROC Curve?
"""