"""
===========================================================================
                RANDOM FOREST - MODEL EVALUATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC Score
- Confusion Matrix
- Classification Report
- ROC Curve

===========================================================================
"""

import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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
# Build Random Forest
# ==========================================================================

model = RandomForestClassifier(

    n_estimators=100,

    criterion="gini",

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

print("="*80)
print("             RANDOM FOREST MODEL EVALUATION")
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

↓

Overall Correct Predictions

------------------------------------------

Precision

↓

Correct Positive Predictions

------------------------------------------

Recall

↓

Actual Positives Found

------------------------------------------

F1 Score

↓

Balance between Precision and Recall

------------------------------------------

ROC AUC

↓

Closer to 1

↓

Better Model
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Evaluate on unseen test data.

- Analyze multiple metrics.

- Use ROC AUC for binary classification.

- Inspect confusion matrix.

- Compare multiple models.

===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Which metrics evaluate Random Forest?

2. What is ROC AUC?

3. Why is Accuracy alone not sufficient?

4. What does Confusion Matrix show?

5. What is Precision?

6. What is Recall?

7. What is F1 Score?

8. Why compare multiple metrics?

9. Which metric is preferred for imbalanced data?

10. How do you evaluate Random Forest performance?
"""