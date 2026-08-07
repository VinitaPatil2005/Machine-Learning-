"""
===========================================================================
            SUPPORT VECTOR MACHINE (SVM) - IMPLEMENTATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- Load Dataset
- Train Test Split
- Feature Scaling
- Build SVM Model
- Train Model
- Predictions
- Probability Prediction
- Compare Different Kernels

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ==========================================================================
# Load Dataset
# ==========================================================================

data = load_breast_cancer(as_frame=True)

df = data.frame

print("=" * 80)
print("             SUPPORT VECTOR MACHINE IMPLEMENTATION")
print("=" * 80)
print()

print("First Five Records")
print(df.head())

print()

print("Dataset Shape :", df.shape)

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

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

print()

# ==========================================================================
# Feature Scaling
# ==========================================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("Feature Scaling Completed")

print()

"""
===========================================================================
WHY FEATURE SCALING?
===========================================================================

SVM calculates distances between data points.

If one feature has a much larger scale than another,
it will dominate the calculations.

Example

Age

20 - 60

Salary

20,000 - 500,000

Salary dominates the model.

StandardScaler converts every feature
to approximately the same scale.

Result

- Better Accuracy
- Faster Convergence
- Better Decision Boundary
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

print("Model Trained Successfully")

print()

# ==========================================================================
# Predictions
# ==========================================================================

predictions = model.predict(

    X_test

)

probabilities = model.predict_proba(

    X_test

)

results = pd.DataFrame({

    "Actual": y_test.values,

    "Predicted": predictions

})

print(results.head())

print()

# ==========================================================================
# Accuracy
# ==========================================================================

accuracy = accuracy_score(

    y_test,

    predictions

)

print("Accuracy :", round(accuracy,4))

print()

# ==========================================================================
# Compare Different Kernels
# ==========================================================================

kernels = [

    "linear",

    "poly",

    "rbf",

    "sigmoid"

]

accuracies = []

print("=" * 80)
print("KERNEL COMPARISON")
print("=" * 80)
print()

for kernel in kernels:

    svm = SVC(

        kernel=kernel,

        probability=True,

        random_state=42

    )

    svm.fit(

        X_train,

        y_train

    )

    pred = svm.predict(

        X_test

    )

    score = accuracy_score(

        y_test,

        pred

    )

    accuracies.append(score)

    print(f"{kernel:<10} Accuracy : {score:.4f}")

print()

# ==========================================================================
# Accuracy Comparison Plot
# ==========================================================================

plt.figure(figsize=(8,5))

plt.bar(

    kernels,

    accuracies

)

plt.xlabel("Kernel")

plt.ylabel("Accuracy")

plt.title("Kernel Comparison")

plt.grid(axis="y")

plt.tight_layout()

plt.show()

# ==========================================================================
# Predict New Samples
# ==========================================================================

new_samples = X.iloc[:5]

new_scaled = scaler.transform(

    new_samples

)

new_predictions = model.predict(

    new_scaled

)

new_probabilities = model.predict_proba(

    new_scaled

)

print("=" * 80)
print("NEW SAMPLE PREDICTIONS")
print("=" * 80)
print()

print("Predicted Classes")

print(new_predictions)

print()

print("Prediction Probabilities")

print(new_probabilities)

print()

# ==========================================================================
# Decision Function
# ==========================================================================

decision_values = model.decision_function(

    X_test

)

print("=" * 80)
print("DECISION FUNCTION")
print("=" * 80)
print()

print("First 10 Decision Function Values")

print(decision_values[:10])

print()

"""
===========================================================================
WHAT IS DECISION FUNCTION?
===========================================================================

Decision Function returns

- Distance of each sample from the Hyperplane.

Interpretation

Positive Value

- Class 1

Negative Value

- Class 0

Larger Absolute Value

- Higher Confidence
"""

"""
===========================================================================
WORKFLOW
===========================================================================

Dataset

↓

Train Test Split

↓

Feature Scaling

↓

SVC()

↓

fit()

↓

predict()

↓

predict_proba()

↓

Evaluation
"""

"""
===========================================================================
WHY DOES SVM REQUIRE SCALING?
===========================================================================

SVM is a distance-based algorithm.

If one feature has a larger numerical range,
it dominates the Hyperplane calculation.

Example

Age

20 - 60

Salary

20,000 - 500,000

Salary dominates.

Scaling converts all features
to a similar range.

Benefits

- Better Accuracy
- Faster Training
- Better Decision Boundary
"""

"""
===========================================================================
IMPORTANT PARAMETERS USED
===========================================================================

kernel

- Type of Kernel

------------------------------------------

C

- Controls Regularization

Small C

- Wider Margin
- More Misclassification

Large C

- Narrow Margin
- Less Misclassification

------------------------------------------

gamma

- Controls Decision Boundary

Small Gamma

- Smooth Boundary

Large Gamma

- Complex Boundary

------------------------------------------

probability

- Enables predict_proba()

Default

False

------------------------------------------

random_state

- Makes Results Reproducible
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
BEST PRACTICES
===========================================================================

- Always Scale Features.
- Start with RBF Kernel.
- Tune C using Cross Validation.
- Tune Gamma Carefully.
- Compare Multiple Kernels.
- Evaluate using Multiple Metrics.
"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Ignoring Feature Scaling.
- Choosing Wrong Kernel.
- Using Very Large C.
- Using Very Large Gamma.
- Evaluating only Training Accuracy.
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
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why is Feature Scaling necessary in SVM?

2. What is the purpose of the C parameter?

3. What does Gamma control?

4. Which Kernel is the default in scikit-learn?

5. Why is RBF Kernel the most commonly used?

6. What is the Decision Function?

7. What is the difference between predict() and predict_proba()?

8. Which Kernel should be used for Linear Data?

9. Which Kernel should be used for Nonlinear Data?

10. What is the training complexity of SVM?

===========================================================================
"""