"""
======================================================================
                        INTRODUCTION TO NUMPY
======================================================================
"""

"""
What is NumPy?
----------------

NumPy stands for Numerical Python.

It is one of the most important Python libraries used for:

- Numerical Computation
- Machine Learning
- Data Science
- Artificial Intelligence
- Deep Learning
- Image Processing

NumPy provides a powerful N-dimensional array object called ndarray.

Syntax:

import numpy as np

Example:

import numpy as np

arr = np.array([1, 2, 3])

Output:

[1 2 3]
"""

# ====================================================================
# Importing NumPy
# ====================================================================

import numpy as np

print("NumPy Version :", np.__version__)


"""
======================================================================
                PYTHON LIST VS NUMPY ARRAY
======================================================================
"""

"""
Python List

• Stores different data types.
• Slower for mathematical operations.
• Uses more memory.

NumPy Array

• Stores same data type.
• Faster computations.
• Uses less memory.
• Supports vectorized operations.
"""

# ====================================================================
# Python List
# ====================================================================

numbers = [10, 20, 30, 40, 50]

print("Python List :", numbers)
print("Type :", type(numbers))

print()

# ====================================================================
# NumPy Array
# ====================================================================

arr = np.array([10, 20, 30, 40, 50])

print("NumPy Array :", arr)
print("Type :", type(arr))


"""
======================================================================
                WHY NUMPY IS FASTER?
======================================================================
"""

"""
Reasons:

1. Written in C language.
2. Continuous memory allocation.
3. Homogeneous data type.
4. Vectorized operations.
"""

# ====================================================================
# Example
# ====================================================================

a = np.array([10, 20, 30])

b = np.array([2, 4, 6])

print("Addition       :", a + b)
print("Subtraction    :", a - b)
print("Multiplication :", a * b)
print("Division       :", a / b)


"""
======================================================================
                    ARRAY PROPERTIES
======================================================================
"""

print("Shape      :", arr.shape)  # (5,) means 1D array with 5 elements..shape returns a tuple representing the dimensions of the array.
print("Size       :", arr.size)   # the total number of elements in the array.
print("Dimensions :", arr.ndim)   # number of dimensions (axes) of the array. For example, a 1D array has ndim=1, a 2D array has ndim=2, and so on.
print("Datatype   :", arr.dtype)  # the data type of the elements in the array. For example, it could be int32, float64, etc.


"""
======================================================================
                    BASIC STATISTICAL FUNCTIONS
======================================================================
"""

marks = np.array([85, 90, 78, 95, 88])

print("Maximum :", np.max(marks))
print("Minimum :", np.min(marks))
print("Average :", np.mean(marks))
print("Sum     :", np.sum(marks))


"""
======================================================================
                    REAL WORLD EXAMPLE
======================================================================

Suppose these are monthly sales of a company.

NumPy can instantly calculate:

- Highest Sales
- Lowest Sales
- Average Sales
- Total Sales
"""

sales = np.array([25000, 32000, 41000, 29000, 37000])

print("Average Sales :", np.mean(sales))
print("Highest Sales :", np.max(sales))
print("Lowest Sales  :", np.min(sales))


"""
======================================================================
                    INTERVIEW QUESTIONS
======================================================================

1. What is NumPy?
2. Why is NumPy faster than Python List?
3. What is ndarray?
4. Difference between List and NumPy Array?
5. What is vectorization?
6. What is shape?
7. What is size?
8. What is ndim?
9. What is dtype?
10. Applications of NumPy?
"""

