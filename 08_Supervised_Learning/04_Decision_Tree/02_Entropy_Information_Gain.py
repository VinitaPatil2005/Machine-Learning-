"""
===========================================================================
            DECISION TREE - ENTROPY & INFORMATION GAIN
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What is Entropy?
- Entropy Formula
- Pure Node
- Impure Node
- Information Gain
- Information Gain Formula
- Choosing Best Split
- Example
- Entropy Visualization

===========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("         DECISION TREE - ENTROPY & INFORMATION GAIN")
print("=" * 80)
print()

"""
===========================================================================
WHAT IS ENTROPY?
===========================================================================

Entropy measures the impurity or uncertainty
of a dataset.

High Entropy

↓

More Disorder

Low Entropy

↓

Less Disorder

Pure Node

↓

Entropy = 0
"""

"""
===========================================================================
ENTROPY FORMULA
===========================================================================

Entropy(S)

=

- Σ Pi log₂(Pi)

Where

Pi

↓

Probability of each class

Range

0

↓

1

0

↓

Pure Node

1

↓

Maximum Impurity
"""

# ==========================================================================
# Entropy Function
# ==========================================================================

def entropy(probabilities):

    entropy_value = 0

    for probability in probabilities:

        if probability > 0:

            entropy_value -= probability * np.log2(probability)

    return entropy_value

# ==========================================================================
# Pure Node
# ==========================================================================

pure = [1.0, 0.0]

print("Pure Node Entropy")

print(entropy(pure))

print()

# ==========================================================================
# Impure Node
# ==========================================================================

impure = [0.5, 0.5]

print("Impure Node Entropy")

print(entropy(impure))

print()

"""
===========================================================================
PURE NODE
===========================================================================

All observations belong to one class.

Example

Yes

Yes

Yes

Yes

Entropy

↓

0

No uncertainty.
"""

"""
===========================================================================
IMPURE NODE
===========================================================================

Mixed classes.

Example

Yes

No

Yes

No

Entropy

↓

1

Maximum uncertainty.
"""

"""
===========================================================================
INFORMATION GAIN
===========================================================================

Information Gain tells us how much uncertainty
is reduced after splitting the dataset.

Higher Information Gain

↓

Better Split

Lower Information Gain

↓

Poor Split
"""

"""
===========================================================================
FORMULA
===========================================================================

Information Gain

=

Entropy(Parent)

-

Weighted Entropy(Children)
"""

# ==========================================================================
# Example
# ==========================================================================

parent_entropy = 1.0

left_entropy = 0.3

right_entropy = 0.4

left_weight = 0.6

right_weight = 0.4

weighted_entropy = (

    left_weight * left_entropy

    +

    right_weight * right_entropy

)

information_gain = (

    parent_entropy

    -

    weighted_entropy

)

print("Parent Entropy :", parent_entropy)

print("Weighted Entropy :", round(weighted_entropy,3))

print("Information Gain :", round(information_gain,3))

print()

"""
===========================================================================
CHOOSING BEST SPLIT
===========================================================================

Feature A

↓

Information Gain

0.42

------------------------------------------

Feature B

↓

Information Gain

0.15

Choose

↓

Feature A
"""

# ==========================================================================
# Entropy Visualization
# ==========================================================================

probabilities = np.linspace(0.01,0.99,100)

entropy_values = []

for probability in probabilities:

    entropy_values.append(

        entropy(

            [probability,1-probability]

        )

    )

plt.figure(figsize=(8,5))

plt.plot(

    probabilities,

    entropy_values,

    linewidth=3

)

plt.title("Entropy Curve")

plt.xlabel("Probability")

plt.ylabel("Entropy")

plt.grid(True)

plt.tight_layout()

plt.show()

"""
===========================================================================
ENTROPY VS INFORMATION GAIN
===========================================================================

Entropy
↓
Measures Impurity

------------------------------------------

Information Gain
↓
Measures Reduction in Impurity

------------------------------------------

Decision Tree selects
↓
Highest Information Gain
"""

"""
===========================================================================
REAL WORLD EXAMPLE
===========================================================================

Loan Dataset
↓
Income
↓
Split
↓
Information Gain = 0.52

------------------------------------------

Age
↓
Split
↓
Information Gain = 0.21

Choose
↓
Income
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Select feature with highest Information Gain.
- Avoid unnecessary splits.
- Use pruning for large trees.
- Compare with Gini Index.
- Validate model performance.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Confusing Entropy with Information Gain.
2. Assuming higher Entropy is better.
3. Ignoring weighted Entropy.
4. Overfitting with too many splits.
5. Selecting random features.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

Entropy
↓
Impurity

------------------------------------------

Information Gain
↓
Reduction in Impurity

------------------------------------------

Highest Information Gain
↓
Best Split
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. What is Entropy?
2. What is Information Gain?
3. Difference between Entropy and Gini?
4. What is a Pure Node?
5. What is an Impure Node?
6. Why does Decision Tree use Information Gain?
7. Which split is selected?
8. Why is Entropy zero for a Pure Node?
9. Can Information Gain be negative?
10. Why is weighted Entropy calculated?
"""