"""
===========================================================================
                RANDOM FOREST - MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project : Breast Cancer Prediction using Random Forest

===========================================================================
Topics Covered

- Load Dataset
- Data Inspection
- Missing Value Check
- Train Test Split
- Model Training
- Predictions
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Feature Importance
- OOB Score
- Business Insights

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    classification_report
)

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("        BREAST CANCER PREDICTION USING RANDOM FOREST")
print("=" * 80)
print()

print("First Five Records")
print(df.head())
print()

print("Dataset Shape :", df.shape)
print()

print("Missing Values")
print(df.isnull().sum())
print()

print("Target Distribution")
print(df["target"].value_counts())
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

    test_size=0.20,

    random_state=42,

    stratify=y

)

# ==========================================================================
# Build Random Forest
# ==========================================================================

model = RandomForestClassifier(

    n_estimators=200,

    criterion="gini",

    max_depth=8,

    bootstrap=True,

    oob_score=True,

    random_state=42

)

# ==========================================================================
# Train Model
# ==========================================================================

model.fit(

    X_train,

    y_train

)

print("Model Trained Successfully")

print()

print("Out Of Bag Score")

print(round(model.oob_score_,4))

print()

# ==========================================================================
# Predictions
# ==========================================================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

results = pd.DataFrame({

    "Actual":y_test.values,

    "Predicted":y_pred

})

print(results.head())

print()

# ==========================================================================
# Evaluation
# ==========================================================================

accuracy = accuracy_score(y_test,y_pred)

precision = precision_score(y_test,y_pred)

recall = recall_score(y_test,y_pred)

f1 = f1_score(y_test,y_pred)

auc = roc_auc_score(y_test,y_prob)

print("Accuracy  :",round(accuracy,4))
print("Precision :",round(precision,4))
print("Recall    :",round(recall,4))
print("F1 Score  :",round(f1,4))
print("ROC AUC   :",round(auc,4))
print()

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

fpr,tpr,_ = roc_curve(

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
# Feature Importance
# ==========================================================================

importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("Top 10 Important Features")

print()

print(importance.head(10))

print()

plt.figure(figsize=(10,6))

plt.barh(

    importance["Feature"][:10],

    importance["Importance"][:10]

)

plt.gca().invert_yaxis()

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.show()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

prediction = model.predict(

    new_samples

)

probability = model.predict_proba(

    new_samples

)

print("Predictions")

print(prediction)

print()

print("Prediction Probabilities")

print(probability)

print()

# ==========================================================================
# Business Insights
# ==========================================================================

print("="*80)

print("BUSINESS INSIGHTS")

print("="*80)

insights=[

"Random Forest combines multiple Decision Trees for higher accuracy.",

"Out-of-Bag Score provides an internal validation estimate.",

"Feature Importance identifies the most influential medical attributes.",

"Bagging helps reduce overfitting compared to a single Decision Tree.",

"The model should assist doctors in diagnosis rather than replace them."

]

for i,insight in enumerate(insights,1):

    print(f"{i}. {insight}")

print()

"""
===========================================================================
CONCLUSION

This project demonstrated a complete Random Forest classification workflow.

Steps Covered

- Data Inspection
- Model Training
- Prediction
- Evaluation
- ROC Analysis
- Feature Importance
- OOB Score
- Business Insights

===========================================================================
INTERVIEW QUESTIONS

1. Why is Random Forest more accurate than a Decision Tree?

2. What is Bagging?

3. What is Bootstrap Sampling?

4. What is OOB Score?

5. Why use many trees?

6. What is Feature Importance?

7. Can Random Forest predict probabilities?

8. What is the role of bootstrap=True?

9. Why is Random Forest less prone to overfitting?

10. Which hyperparameters most affect Random Forest performance?

===========================================================================
"""