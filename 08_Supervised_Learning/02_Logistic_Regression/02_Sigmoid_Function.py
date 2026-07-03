"""
===========================================================================
                LOGISTIC REGRESSION - SIGMOID FUNCTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Sigmoid Function?
- Why Sigmoid?
- Sigmoid Equation
- Probability
- Decision Boundary
- Odds
- Log Odds (Logit)
- How Logistic Regression Works
- Sigmoid Curve
- Best Practices
- Errors
- Memory Tips
- Interview Questions

===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("              LOGISTIC REGRESSION - SIGMOID FUNCTION")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS THE SIGMOID FUNCTION?
===========================================================================

The Sigmoid Function converts any real number into a
probability between 0 and 1.

Example

Input

-10
0
5
15

↓

Output

0.00
0.50
0.99
1.00

This makes it suitable for Classification problems.
"""

"""
===========================================================================
SIGMOID EQUATION
===========================================================================

                 1
P = --------------------------
      1 + e^(-z)

where

z = wx + b

w = Weight

x = Input Feature

b = Bias (Intercept)

P = Probability
"""

# ==========================================================================
# Generate Sigmoid Curve
# ==========================================================================

x = np.linspace(-10, 10, 200)

y = 1 / (1 + np.exp(-x))

plt.figure(figsize=(8,5))

plt.plot(x, y, linewidth=3)

plt.axhline(0.5, color="red", linestyle="--")
plt.axvline(0, color="gray", linestyle="--")

plt.title("Sigmoid Function")
plt.xlabel("z")
plt.ylabel("Probability")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
WHY SIGMOID?
===========================================================================

Linear Regression

↓

Can produce values

-20

5

200

Classification requires

↓

Probability

0 → 1

Therefore Logistic Regression applies
the Sigmoid Function.
"""

"""
===========================================================================
PROBABILITY
===========================================================================

Probability ranges between

0

and

1

Example

0.90

↓

90% chance

----------------------------------------

0.20

↓

20% chance
"""

"""
===========================================================================
DECISION BOUNDARY
===========================================================================

Default Threshold

0.50

Probability >= 0.50

↓

Class 1

----------------------------------------

Probability < 0.50

↓

Class 0
"""

# ==========================================================================
# Decision Boundary Example
# ==========================================================================

sample_probabilities = np.array([0.15, 0.32, 0.49, 0.51, 0.80, 0.97])

predictions = (sample_probabilities >= 0.5).astype(int)

print("Probability Predictions")
print("-----------------------")

for p, pred in zip(sample_probabilities, predictions):
    print(f"{p:.2f}  --->  Class {pred}")

print()

"""
===========================================================================
ODDS
===========================================================================

Odds represent

Probability of Success

----------------------

Probability of Failure

Example

P = 0.80

Odds

0.80 / 0.20

=

4

Meaning

Success is 4 times more likely.
"""

"""
===========================================================================
LOG ODDS (LOGIT)
===========================================================================

Logistic Regression actually models

Log(Odds)

instead of Probability.

After calculating Log Odds,

the Sigmoid Function converts them into Probability.
"""

"""
===========================================================================
HOW LOGISTIC REGRESSION WORKS
===========================================================================

Input Features
↓
Linear Equation
↓
Log Odds
↓
Sigmoid Function
↓
Probability
↓
Decision Boundary
↓
Final Class
"""

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

Email
↓
Spam / Not Spam

----------------------------------------

Patient
↓
Disease / Healthy

----------------------------------------

Customer
↓
Churn / No Churn

----------------------------------------

Loan
↓
Approved / Rejected
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Scale numerical features.
- Understand probability before classification.
- Tune threshold when necessary.
- Use probability instead of only predicted class.
- Evaluate using multiple metrics.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Assuming Sigmoid predicts only 0 or 1.
2. Confusing probability with class labels.
3. Using default threshold without validation.
4. Ignoring probability outputs.
5. Assuming Sigmoid removes all non-linearity.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Input
↓
Linear Equation
↓
Sigmoid
↓
Probability
↓
Decision Boundary
↓
Prediction
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is the Sigmoid Function?
2. Why is Sigmoid used in Logistic Regression?
3. What is the range of the Sigmoid Function?
4. What is a Decision Boundary?
5. What is Probability?
6. What are Odds?
7. What are Log Odds?
8. Why can't Linear Regression use Sigmoid directly?
9. How does Logistic Regression make predictions?
10. Why does Logistic Regression predict probabilities first?
"""