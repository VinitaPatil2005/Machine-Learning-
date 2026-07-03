"""
===========================================================================
                K-NEAREST NEIGHBORS - MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project : Breast Cancer Prediction using KNN

===========================================================================
Topics Covered

- Load Dataset
- Data Inspection
- Missing Value Check
- Feature Scaling
- Train-Test Split
- Model Training
- Predictions
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Business Insights
- Conclusion

===========================================================================
"""

import pandas as pd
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
print("      BREAST CANCER PREDICTION USING KNN")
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
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ==========================================================================
# Model Building
# ==========================================================================

model = KNeighborsClassifier(

    n_neighbors=5,

    metric="minkowski"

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

    "Actual":y_test.values,

    "Predicted":y_pred

})

print(results.head())

print()

# ==========================================================================
# Evaluation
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

print("Accuracy  :", round(accuracy,4))

print("Precision :", round(precision,4))

print("Recall    :", round(recall,4))

print("F1 Score  :", round(f1,4))

print("ROC AUC   :", round(auc,4))

print()

# ==========================================================================
# Classification Report
# ==========================================================================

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

insights = [

    "KNN predicts disease based on similarity to previous patients.",

    "Feature scaling significantly improves KNN performance.",

    "Choosing the correct K value improves prediction accuracy.",

    "ROC AUC helps evaluate model performance.",

    "The model assists doctors but should not replace clinical diagnosis."

]

for i, insight in enumerate(insights,1):

    print(f"{i}. {insight}")

print()

"""
===========================================================================
CONCLUSION

This project demonstrated the complete implementation of KNN for
Breast Cancer Prediction.

Steps Covered

- Data Inspection
- Feature Scaling
- Train-Test Split
- Model Training
- Predictions
- Model Evaluation
- ROC Analysis
- Business Insights

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES

- Always scale numerical features.
- Use odd values of K.
- Compare multiple K values.
- Evaluate with multiple metrics.
- Test on unseen data.

===========================================================================
"""

"""
===========================================================================
ERRORS

1. Ignoring Feature Scaling.
2. Choosing K randomly.
3. Using only Accuracy.
4. Ignoring ROC AUC.
5. Evaluating on training data.

===========================================================================
"""

"""
===========================================================================
INTERVIEW QUESTIONS

1. Why is Feature Scaling important in KNN?
2. Why was K = 5 selected?
3. What happens if K = 1?
4. Why use ROC AUC?
5. What is the role of Confusion Matrix?
6. How does KNN make predictions?
7. Can KNN predict probabilities?
8. Why is Breast Cancer dataset suitable?
9. Difference between Logistic Regression and KNN?
10. Which algorithm performed better and why?

========================================================================
"""