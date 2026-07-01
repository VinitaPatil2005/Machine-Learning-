"""
===========================================================================
                    LINEAR REGRESSION - INTRODUCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Machine Learning?
- What is Supervised Learning?
- What is Linear Regression?
- Types of Linear Regression
- Regression vs Classification
- Machine Learning Workflow
- Applications
- Advantages
- Disadvantages

===========================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================================
# Load Dataset
# ==========================================================================

df = pd.read_csv("../datasets/Salary_Data.csv")

print("=" * 80)
print("                LINEAR REGRESSION - INTRODUCTION")
print("=" * 80)
print()

print("First 5 Records")
print(df.head())
print()

print("Dataset Shape :", df.shape)
print()

"""
===========================================================================
WHAT IS MACHINE LEARNING?
===========================================================================

Machine Learning is a branch of Artificial Intelligence
that enables computers to learn patterns from data and
make predictions without being explicitly programmed.
"""

"""
===========================================================================
WHAT IS SUPERVISED LEARNING?
===========================================================================

Supervised Learning learns from labeled data.

Input (X)
↓
Model
↓
Output (y)

Example

Years of Experience
↓
Salary
"""

"""
===========================================================================
WHAT IS LINEAR REGRESSION?
===========================================================================

Linear Regression is a Supervised Machine Learning
algorithm used to predict continuous numerical values.

It finds the best-fit straight line that represents the
relationship between input features and the target.
"""

"""
===========================================================================
TYPES OF LINEAR REGRESSION
===========================================================================

1. Simple Linear Regression
   One Independent Variable

2. Multiple Linear Regression
   Multiple Independent Variables
"""

"""
===========================================================================
REGRESSION VS CLASSIFICATION
===========================================================================

Regression

- Predicts Continuous Values
- Example: Salary Prediction

Classification

- Predicts Categories
- Example: Spam Detection
"""

# ==========================================================================
# Visualize Dataset
# ==========================================================================

plt.figure(figsize=(7,5))
plt.scatter(df["YearsExperience"], df["Salary"])
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.grid(True)
plt.tight_layout()
plt.show()

"""
===========================================================================
MACHINE LEARNING WORKFLOW
===========================================================================

Dataset
↓

Data Cleaning

↓

EDA

↓

Feature Engineering

↓

Train-Test Split

↓

Model Training

↓

Prediction

↓

Evaluation

↓

Deployment
"""

"""
===========================================================================
REAL WORLD APPLICATIONS
===========================================================================

- House Price Prediction
- Salary Prediction
- Sales Forecasting
- Stock Price Analysis
- Demand Forecasting
- Insurance Cost Prediction
"""

"""
===========================================================================
ADVANTAGES
===========================================================================

- Simple to understand.
- Easy to implement.
- Fast to train.
- Highly interpretable.
- Works well for linear relationships.
"""

"""
===========================================================================
DISADVANTAGES
===========================================================================

- Assumes a linear relationship.
- Sensitive to outliers.
- Cannot model complex patterns.
- Performance decreases on non-linear data.
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Perform EDA before training.
- Handle missing values.
- Remove unnecessary outliers.
- Check model assumptions.
- Evaluate using multiple metrics.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not use Linear Regression for classification.
2. Do not ignore outliers.
3. Check assumptions before training.
4. Avoid data leakage.
5. Always evaluate on unseen data.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Linear Regression
↓
Continuous Output

Simple
↓
One Feature

Multiple
↓
Many Features

Output
↓
Best Fit Line
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Linear Regression?
2. Why is it called supervised learning?
3. Difference between Regression and Classification?
4. What are the types of Linear Regression?
5. Give real-world applications of Linear Regression.
6. When should Linear Regression not be used?
7. What kind of output does Linear Regression predict?
8. Why is Linear Regression popular?
9. What is the best-fit line?
10. What is the next step after EDA?
"""
