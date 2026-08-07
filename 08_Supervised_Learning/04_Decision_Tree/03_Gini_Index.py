"""
===========================================================================
                DECISION TREE - GINI INDEX
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Gini Index?
- Gini Formula
- Pure Node
- Impure Node
- CART Algorithm
- Gini Calculation
- Gini vs Entropy
- Gini Visualization

===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("               DECISION TREE - GINI INDEX")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS GINI INDEX?
===========================================================================

Gini Index measures the impurity of a dataset.

Lower Gini

↓

Better Split

Higher Gini

↓

More Impurity

Decision Trees using CART
select the split with the lowest Gini Index.
"""

"""
===========================================================================
GINI FORMULA
===========================================================================

Gini(S)

=

1 - Σ(Pi²)

Where

Pi

↓

Probability of each class

Range

0

↓

0.5 (Binary Classification)

0

↓

Pure Node
"""

# ==========================================================================
# Gini Function
# ==========================================================================

def gini(probabilities):

    gini_value = 1

    for probability in probabilities:

        gini_value -= probability ** 2

    return gini_value

# ==========================================================================
# Pure Node
# ==========================================================================

pure = [1.0, 0.0]

print("Pure Node Gini")

print(gini(pure))

print()

# ==========================================================================
# Impure Node
# ==========================================================================

impure = [0.5, 0.5]

print("Impure Node Gini")

print(round(gini(impure),3))

print()

"""
===========================================================================
PURE NODE
===========================================================================

All observations belong
to one class.

Example

Yes

Yes

Yes

Yes

Gini

↓

0
"""

"""
===========================================================================
IMPURE NODE
===========================================================================

Mixed Classes

Example

Yes

No

Yes

No

Gini

↓

0.5

Maximum impurity for
binary classification.
"""

"""
===========================================================================
GINI CALCULATION EXAMPLE
===========================================================================

Class Yes = 6

Class No = 4

Probability

Yes = 0.6

No = 0.4

Gini

=

1 - (0.6² + 0.4²)

=

1 - (0.36 + 0.16)

=

0.48
"""

# ==========================================================================
# Example Calculation
# ==========================================================================

probabilities = [0.6, 0.4]

print("Example Gini")

print(round(gini(probabilities),3))

print()

"""
===========================================================================
CART ALGORITHM
===========================================================================

CART

↓

Classification And Regression Tree

Uses

↓

Gini Index

Unlike ID3,

CART creates

Binary Splits only.
"""

"""
===========================================================================
CHOOSING BEST SPLIT
===========================================================================

Feature A

↓

Gini = 0.12

------------------------------------------

Feature B

↓

Gini = 0.31

Choose

↓

Feature A
"""

# ==========================================================================
# Gini Visualization
# ==========================================================================

prob = np.linspace(0,1,100)

gini_values = []

for p in prob:

    gini_values.append(

        gini([p,1-p])

    )

plt.figure(figsize=(8,5))

plt.plot(

    prob,

    gini_values,

    linewidth=3

)

plt.title("Gini Index Curve")

plt.xlabel("Probability")

plt.ylabel("Gini Index")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
ENTROPY VS GINI
===========================================================================

Entropy

- Uses Logarithm

- Slower

- Used in ID3

------------------------------------------

Gini

- No Logarithm

- Faster

- Used in CART

------------------------------------------

Both

↓

Measure Impurity
"""

"""
===========================================================================
REAL WORLD EXAMPLE
===========================================================================

Bank Loan Prediction

Split by Income

↓

Gini = 0.18

------------------------------------------

Split by Age

↓

Gini = 0.34

Choose

↓

Income
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Prefer lower Gini.

- Use pruning.

- Avoid overfitting.

- Compare with Entropy.

- Validate on test data.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Confusing Gini with Accuracy.

2. Assuming higher Gini is better.

3. Ignoring pruning.

4. Overfitting the tree.

5. Using training accuracy only.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Gini

↓

Impurity

------------------------------------------

Lower Gini

↓

Better Split

------------------------------------------

Used By

↓

CART
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Gini Index?

2. What is the Gini Formula?

3. Why is Gini zero for a Pure Node?

4. Which algorithm uses Gini?

5. Difference between Gini and Entropy?

6. Which is faster?

7. Why does CART use Gini?

8. What is a Binary Split?

9. Which split is selected?

10. Is lower Gini better or higher Gini better?
"""