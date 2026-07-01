"""
======================================================================
                        NUMPY RANDOM MODULE
======================================================================
"""

"""
What is NumPy Random Module?
----------------------------

The Random Module is used to generate random numbers,
random arrays, and random samples.

It is one of the most important modules in

- Machine Learning
- Data Science
- Deep Learning
- Statistics
- Simulations

Applications

- Dummy Dataset Creation
- Random Sampling
- Weight Initialization
- Data Augmentation
- Probability Simulation
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Random Integer
======================================================================
"""

"""
Syntax

np.random.randint(start, stop)

stop value is excluded.
"""

print("Random Integer")

print(np.random.randint(1,10))

print()


"""
======================================================================
                Random Integer Array
======================================================================
"""

"""
Syntax

np.random.randint(start, stop, size)
"""

numbers = np.random.randint(1,100,10)

print(numbers)

print()


"""
======================================================================
                Random 2-D Integer Array
======================================================================
"""

marks = np.random.randint(35,101,(4,5))

print(marks)

print()


"""
======================================================================
                Random Floating Numbers
======================================================================
"""

"""
Syntax

np.random.rand()

Range

0 to 1
"""

print(np.random.rand())

print()

print(np.random.rand(5))

print()

print(np.random.rand(3,4))

print()


"""
======================================================================
                Random Normal Distribution
======================================================================
"""

"""
Syntax

np.random.randn()

Generates values from
Normal Distribution.

Mean ≈ 0

Standard Deviation ≈ 1
"""

print(np.random.randn())

print()

print(np.random.randn(5))

print()

print(np.random.randn(3,3))

print()


"""
======================================================================
                Random Decimal Numbers
======================================================================
"""

"""
Syntax

np.random.uniform(start, stop, size)
"""

temperature = np.random.uniform(20,40,10)

print(temperature)

print()


"""
======================================================================
                Random Choice
======================================================================
"""

"""
Randomly selects values.

Syntax

np.random.choice(sequence)
"""

colors = ["Red","Blue","Green","Yellow"]

print(np.random.choice(colors))

print()

print(np.random.choice(colors,5))

print()


"""
======================================================================
                Random Choice with Probability
======================================================================
"""

"""
Syntax

np.random.choice(values,size,p=probability)
"""

result = np.random.choice(

["Pass","Fail"],

20,

p=[0.8,0.2]

)

print(result)

print()


"""
======================================================================
                Random Seed
======================================================================
"""

"""
Definition

Seed generates the same random
numbers every time.

Useful for

- Reproducibility
- Machine Learning
- Research
"""

np.random.seed(10)

print(np.random.randint(1,100,5))

print()

np.random.seed(10)

print(np.random.randint(1,100,5))

print()


"""
======================================================================
                Shuffle
======================================================================
"""

"""
Shuffles the original array.
"""

cards = np.arange(1,11)

print(cards)

print()

np.random.shuffle(cards)

print(cards)

print()


"""
======================================================================
                Permutation
======================================================================
"""

"""
Returns a shuffled copy.

Original array remains unchanged.
"""

numbers = np.arange(1,11)

print(numbers)

print()

print(np.random.permutation(numbers))

print()

print(numbers)

print()


"""
======================================================================
                Random Sampling
======================================================================
"""

students = np.arange(1,101)

sample = np.random.choice(

students,

10,

replace=False

)

print(sample)

print()


"""
======================================================================
                Real World Example
======================================================================

Suppose

100 students

Need 20 students for survey.

Random sampling avoids bias.
"""

students = np.arange(1,101)

survey = np.random.choice(

students,

20,

replace=False

)

print(survey)

print()


"""
======================================================================
                Dummy Dataset Generation
======================================================================
"""

ages = np.random.randint(18,60,100)

salary = np.random.randint(20000,120000,100)

print("Age")

print(ages)

print()

print("Salary")

print(salary)

print()


"""
======================================================================
                Simulating Dice Roll
======================================================================
"""

dice = np.random.randint(1,7,10)

print(dice)

print()


"""
======================================================================
                Simulating Coin Toss
======================================================================
"""

coin = np.random.choice(

["Head","Tail"],

20

)

print(coin)

print()

"""
======================================================================
                Interview Questions
======================================================================

1.

Difference between rand() and randint()?

2.

Difference between shuffle() and permutation()?

3.

Why do we use seed()?

4.

What is random sampling?

5.

Difference between rand() and randn()?

6.

Applications of random numbers?

7.

How do you generate random integers?

8.

What is probability-based choice()?

9.

What is dummy dataset?

10.

Why is Random Module important in ML?

======================================================================
                        END OF FILE
======================================================================
"""