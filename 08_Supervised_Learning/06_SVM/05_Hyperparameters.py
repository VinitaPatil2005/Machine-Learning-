"""
===========================================================================
            SUPPORT VECTOR MACHINE - HYPERPARAMETERS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- C Parameter
- Kernel
- Gamma
- Degree
- coef0
- Probability
- Shrinking
- Decision Function Shape
- Hyperparameter Comparison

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
# Hyperparameter Comparison
# ==========================================================================

configs = [

    {
        "kernel":"linear",
        "C":0.1,
        "gamma":"scale"
    },

    {
        "kernel":"linear",
        "C":1,
        "gamma":"scale"
    },

    {
        "kernel":"rbf",
        "C":1,
        "gamma":"scale"
    },

    {
        "kernel":"rbf",
        "C":10,
        "gamma":"scale"
    },

    {
        "kernel":"poly",
        "C":1,
        "gamma":"scale"
    }

]

results = []

for config in configs:

    model = SVC(

        kernel=config["kernel"],

        C=config["C"],

        gamma=config["gamma"],

        random_state=42

    )

    model.fit(

        X_train,

        y_train

    )

    prediction = model.predict(

        X_test

    )

    accuracy = accuracy_score(

        y_test,

        prediction

    )

    results.append({

        "Kernel":config["kernel"],

        "C":config["C"],

        "Gamma":config["gamma"],

        "Accuracy":round(accuracy,4)

    })

results = pd.DataFrame(results)

print("=" * 80)
print("              SVM HYPERPARAMETER COMPARISON")
print("=" * 80)

print()

print(results)

print()

# ==========================================================================
# Accuracy Comparison
# ==========================================================================

plt.figure(figsize=(8,5))

plt.plot(

    range(len(results)),

    results["Accuracy"],

    marker="o",

    linewidth=2

)

plt.xticks(

    range(len(results)),

    [f"Model {i+1}" for i in range(len(results))]

)

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.title("Hyperparameter Comparison")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
IMPORTANT HYPERPARAMETERS
===========================================================================

kernel

- Type of Kernel

Options

- linear
- poly
- rbf
- sigmoid

------------------------------------------

C

- Regularization Parameter

Small C

- Wider Margin
- More Misclassification
- Better Generalization

Large C

- Narrow Margin
- Less Misclassification
- Risk of Overfitting

------------------------------------------

gamma

- Controls Decision Boundary

Small Gamma

- Smooth Boundary
- Simpler Model

Large Gamma

- Complex Boundary
- Risk of Overfitting

------------------------------------------

degree

- Used only for Polynomial Kernel

Higher Degree

- More Complex Boundary

------------------------------------------

coef0

- Independent Term

Used by

- Polynomial Kernel
- Sigmoid Kernel

------------------------------------------

probability

- Enables predict_proba()

Default

False

------------------------------------------

shrinking

- Uses Shrinking Heuristic

Default

True

- Faster Optimization

------------------------------------------

decision_function_shape

Options

- ovo
- ovr

Default

- ovr

"""

"""
===========================================================================
CHOOSING C
===========================================================================

Small C

- Allows Classification Errors
- Better Generalization

Large C

- Penalizes Errors More
- Smaller Margin
- May Overfit
"""

"""
===========================================================================
CHOOSING GAMMA
===========================================================================

Small Gamma

- Smooth Decision Boundary

- Better Generalization

Large Gamma

- Very Complex Decision Boundary

- Can Overfit

"""

"""
===========================================================================
CHOOSING KERNEL
===========================================================================

Linear

- Linearly Separable Data

Polynomial

- Curved Relationships

RBF

- Highly Nonlinear Data

Sigmoid

- Neural Network Style Problems

"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Always Scale Features.
- Start with RBF Kernel.
- Tune C using Grid Search.
- Tune Gamma Carefully.
- Compare Multiple Kernels.
- Use Cross Validation.

"""

"""
===========================================================================
COMMON MISTAKES
===========================================================================

- Ignoring Feature Scaling.
- Choosing Wrong Kernel.
- Using Very Large C.
- Using Very Large Gamma.
- Ignoring Cross Validation.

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

"""

"""
===========================================================================
MEMORY TRICK
===========================================================================

Kernel

↓

C

↓

Gamma

↓

Degree

↓

Prediction

"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is the C parameter?

2. What happens if C is very large?

3. What happens if C is very small?

4. What is Gamma?

5. What happens if Gamma is very large?

6. Which kernel uses Degree?

7. Which kernels use coef0?

8. What is probability=True?

9. What is shrinking?

10. What is decision_function_shape?

===========================================================================
"""