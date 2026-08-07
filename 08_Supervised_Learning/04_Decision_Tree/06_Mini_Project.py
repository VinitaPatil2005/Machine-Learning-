"""
===========================================================================
                DECISION TREE - MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project : Breast Cancer Prediction using Decision Tree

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
- Tree Visualization
- Feature Importance
- Business Insights

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
print("        BREAST CANCER PREDICTION USING DECISION TREE")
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
# Build Model
# ==========================================================================

model = DecisionTreeClassifier(

    criterion="gini",

    max_depth=5,

    min_samples_split=4,

    min_samples_leaf=2,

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

plt.title("Top 10 Feature Importances")

plt.tight_layout()

plt.show()

# ==========================================================================
# Decision Tree Visualization
# ==========================================================================

plt.figure(figsize=(18,10))

plot_tree(

    model,

    feature_names=X.columns,

    class_names=["Malignant","Benign"],

    filled=True,

    rounded=True,

    fontsize=8

)

plt.title("Decision Tree")

plt.show()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

prediction = model.predict(new_samples)

probability = model.predict_proba(new_samples)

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

"Decision Tree provides highly interpretable predictions.",

"Doctors can understand prediction rules using the tree.",

"Feature Importance identifies the most influential medical features.",

"Pruning helps improve model generalization.",

"The model should support medical experts rather than replace them."

]

for i,insight in enumerate(insights,1):

    print(f"{i}. {insight}")

print()

"""
===========================================================================
CONCLUSION

This project demonstrated the complete workflow of a Decision Tree
classification model.

Steps Covered

- Data Inspection
- Model Training
- Prediction
- Evaluation
- ROC Analysis
- Feature Importance
- Tree Visualization
- Business Insights


===========================================================================
BEST PRACTICES

- Tune tree depth.
- Apply pruning.
- Analyze feature importance.
- Validate on unseen data.
- Compare Gini and Entropy.

===========================================================================
INTERVIEW QUESTIONS

1. Why is Decision Tree interpretable?
2. Why is pruning important?
3. Difference between Gini and Entropy?
4. Why use max_depth?
5. What is Feature Importance?
6. How are predictions made?
7. Can Decision Trees predict probabilities?
8. Why visualize the tree?
9. What is overfitting?
10. Why is Breast Cancer dataset suitable?

===========================================================================
"""