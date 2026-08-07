"""
===========================================================================
                SUPPORT VECTOR MACHINE - MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project : Breast Cancer Prediction using SVM

===========================================================================
Topics Covered

- Load Dataset
- Data Inspection
- Missing Value Check
- Target Distribution
- Train Test Split
- Feature Scaling
- Build Model
- Train Model
- Predictions
- Model Evaluation

===========================================================================
"""

import pandas as pd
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
    roc_auc_score
)

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("           BREAST CANCER PREDICTION USING SVM")
print("=" * 80)
print()

# ==========================================================================
# Data Inspection
# ==========================================================================

print("First Five Records")

print(df.head())

print()

print("Dataset Shape :", df.shape)

print()

print("Column Names")

print(df.columns.tolist())

print()

print("Dataset Information")

print(df.info())

print()

print("Statistical Summary")

print(df.describe())

print()

# ==========================================================================
# Missing Values
# ==========================================================================

print("=" * 80)
print("MISSING VALUES")
print("=" * 80)

print()

print(df.isnull().sum())

print()

# ==========================================================================
# Target Distribution
# ==========================================================================

print("=" * 80)
print("TARGET DISTRIBUTION")
print("=" * 80)

print()

print(df["target"].value_counts())

print()

plt.figure(figsize=(6,4))

df["target"].value_counts().plot(kind="bar")

plt.title("Target Distribution")

plt.xlabel("Class")

plt.ylabel("Count")

plt.tight_layout()

plt.show()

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

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("=" * 80)
print("TRAIN TEST SPLIT")
print("=" * 80)

print()

print("Training Samples :", X_train.shape)

print("Testing Samples  :", X_test.shape)

print()

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(

    X_train

)

X_test = scaler.transform(

    X_test

)

print("Feature Scaling Completed")

print()

"""
===========================================================================
WHY FEATURE SCALING?
===========================================================================

Support Vector Machine is based on distance calculations.

If one feature has a much larger numerical range than another,
it dominates the optimization process.

Feature Scaling

- Brings all features to a similar scale.
- Improves Accuracy.
- Speeds up Training.
- Produces a Better Decision Boundary.
"""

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

print("=" * 80)
print("MODEL TRAINING")
print("=" * 80)

print()

print("Model Trained Successfully")

print()

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(

    X_test

)

y_prob = model.predict_proba(

    X_test

)[:,1]

results = pd.DataFrame({

    "Actual": y_test.values,

    "Predicted": y_pred

})

print("Prediction Sample")

print()

print(results.head())

print()

# ==========================================================================
# Model Evaluation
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
print("MODEL PERFORMANCE")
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

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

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

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

new_scaled = scaler.transform(

    new_samples

)

prediction = model.predict(

    new_scaled

)

probability = model.predict_proba(

    new_scaled

)

print("=" * 80)
print("NEW SAMPLE PREDICTIONS")
print("=" * 80)

print()

print("Predicted Classes")

print(prediction)

print()

print("Prediction Probabilities")

print(probability)

print()

# ==========================================================================
# Decision Function
# ==========================================================================

decision_scores = model.decision_function(

    X_test

)

print("=" * 80)
print("DECISION FUNCTION")
print("=" * 80)

print()

print("First 10 Decision Scores")

print(decision_scores[:10])

print()

"""
===========================================================================
BUSINESS INSIGHTS
===========================================================================

- SVM achieves high accuracy for binary classification problems.

- Feature Scaling significantly improves model performance.

- The RBF Kernel handles nonlinear relationships effectively.

- The model can assist doctors in identifying cancer cases.

- SVM should support medical professionals rather than replace them.

- False Negatives should be minimized because missing a cancer case
  can have serious consequences.
"""

"""
===========================================================================
PROJECT WORKFLOW
===========================================================================

Dataset

↓

Data Inspection

↓

Missing Value Check

↓

Train Test Split

↓

Feature Scaling

↓

SVM Model

↓

Prediction

↓

Evaluation

↓

ROC Curve

↓

Business Insights
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Always Scale Features before training SVM.

- Start with the RBF Kernel.

- Tune C and Gamma using Cross Validation.

- Compare Multiple Kernels.

- Evaluate using Accuracy, Precision, Recall,
  F1 Score and ROC AUC.

- Use GridSearchCV or RandomizedSearchCV for
  Hyperparameter Tuning.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Ignoring Feature Scaling.

- Choosing an Incorrect Kernel.

- Using a Very Large Value of C.

- Using a Very Large Value of Gamma.

- Evaluating only Training Accuracy.

- Ignoring Class Imbalance.
"""

"""
===========================================================================
TIME COMPLEXITY
===========================================================================

Training

- O(n²) to O(n³)

Prediction

- O(Number of Support Vectors)

Space Complexity

- O(n × Features)

where

n = Number of Training Samples
"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Dataset

↓

Scaling

↓

Kernel

↓

Hyperplane

↓

Support Vectors

↓

Prediction

↓

Evaluation
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why is Feature Scaling important in SVM?

2. Which Kernel performs best for nonlinear data?

3. What is the purpose of the C parameter?

4. What is Gamma?

5. Why does SVM use Support Vectors?

6. What is the Decision Function?

7. Why is the RBF Kernel commonly used?

8. Which evaluation metric is most important for cancer prediction?

9. Why should Recall be high in medical datasets?

10. How can SVM performance be improved?
"""

"""
===========================================================================
CONCLUSION
===========================================================================

In this project, we built a Support Vector Machine model for Breast Cancer
Prediction.

Steps Performed

- Data Inspection
- Missing Value Check
- Feature Scaling
- Model Training
- Prediction
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Business Insights

The SVM model achieved high classification performance and demonstrated
why Support Vector Machines are among the most effective algorithms for
binary classification problems.

===========================================================================
"""