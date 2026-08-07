"""
===========================================================================
                SUPPORT VECTOR MACHINE - MODEL EVALUATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- Classification Report
- ROC Curve

===========================================================================
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

    test_size=0.20,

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
# Build SVM Model
# ==========================================================================

model = SVC(

    kernel="rbf",

    C=1.0,

    gamma="scale",

    probability=True,

    random_state=42

)

# ==========================================================================
# Train Model
# ==========================================================================

model.fit(

    X_train,

    y_train

)

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(

    X_test

)

y_prob = model.predict_proba(

    X_test

)[:,1]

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

print("=" * 80)
print("              SUPPORT VECTOR MACHINE MODEL EVALUATION")
print("=" * 80)
print()

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {auc:.4f}")

print()

# ==========================================================================
# Classification Report
# ==========================================================================

print("=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)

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

    linewidth=2,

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

- Overall Correct Predictions

------------------------------------------

Precision

- Correct Positive Predictions

------------------------------------------

Recall

- Actual Positives Correctly Identified

------------------------------------------

F1 Score

- Balance between Precision and Recall

------------------------------------------

ROC AUC

- Measures Class Separation

- Closer to 1 indicates Better Performance
"""

"""
===========================================================================
WHEN TO USE EACH METRIC
===========================================================================

Accuracy

- Balanced Dataset

------------------------------------------

Precision

- Cost of False Positives is High

Example

- Spam Detection

------------------------------------------

Recall

- Cost of False Negatives is High

Example

- Cancer Detection

------------------------------------------

F1 Score

- Imbalanced Dataset

- Need Balance between Precision and Recall

------------------------------------------

ROC AUC

- Compare Different Classification Models
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Always evaluate on Test Data.
- Analyze Multiple Metrics.
- Inspect Confusion Matrix.
- Compare ROC AUC.
- Use Cross Validation for Reliable Results.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Using only Accuracy.
- Ignoring Precision and Recall.
- Ignoring ROC AUC.
- Evaluating only Training Accuracy.
- Ignoring Class Imbalance.
"""

"""
===========================================================================
TIME COMPLEXITY
===========================================================================

Confusion Matrix

- O(n)

Classification Report

- O(n)

ROC Curve

- O(n)

where

n = Number of Test Samples
"""

"""
===========================================================================
MEMORY TRICK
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

↓

Confusion Matrix
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Which metrics are used to evaluate SVM?

2. Why is Accuracy alone not enough?

3. What is Precision?

4. What is Recall?

5. What is F1 Score?

6. What is ROC AUC?

7. What does the Confusion Matrix show?

8. Which metric is preferred for Imbalanced Data?

9. Why use Classification Report?

10. Why compare Multiple Evaluation Metrics?

===========================================================================
"""