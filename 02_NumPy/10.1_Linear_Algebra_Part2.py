"""
======================================================================
                    NUMPY LINEAR ALGEBRA
                            PART - 2
======================================================================
"""

"""
This section covers:

- Determinant
- Inverse Matrix
- Matrix Rank
- Trace
- Solving Linear Equations
- Matrix Norm
- Real World Examples
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Sample Matrix
======================================================================
"""

A = np.array([
    [4,7],
    [2,6]
])

print("Matrix A")

print(A)

print()


"""
======================================================================
                    Determinant
======================================================================
"""

"""
Definition

Determinant is a special value calculated from a square matrix.

It tells us whether a matrix is invertible.

If determinant = 0

Matrix cannot have an inverse.

Syntax

np.linalg.det(matrix)
"""

det = np.linalg.det(A)

print("Determinant")

print(det)

print()


"""
======================================================================
                    Inverse Matrix
======================================================================
"""

"""
Definition

Inverse matrix is similar to division in normal numbers.

If

A * A⁻¹ = I

then

A⁻¹ is the inverse of A.

Syntax

np.linalg.inv(matrix)
"""

inverse = np.linalg.inv(A)

print("Inverse Matrix")

print(inverse)

print()

print("Verification")

print(A @ inverse)

print()


"""
======================================================================
                    Matrix Rank
======================================================================
"""

"""
Definition

Rank tells us

How many independent rows or columns
exist in a matrix.

Syntax

np.linalg.matrix_rank(matrix)
"""

print("Rank")

print(np.linalg.matrix_rank(A))

print()


"""
======================================================================
                    Trace
======================================================================
"""

"""
Definition

Trace is the sum of diagonal elements.

Syntax

np.trace(matrix)
"""

print("Trace")

print(np.trace(A))

print()


"""
======================================================================
                    Matrix Norm
======================================================================
"""

"""
Definition

Norm represents the size (or length)
of a matrix.

Syntax

np.linalg.norm(matrix)
"""

print("Norm")

print(np.linalg.norm(A))

print()


"""
======================================================================
                    Solving Linear Equations
======================================================================
"""

"""
Suppose

2x + y = 8

x + 3y = 13

Represent as

AX = B

Then

X = A⁻¹B

NumPy provides solve().
"""

A = np.array([
    [2,1],
    [1,3]
])

B = np.array([8,13])

solution = np.linalg.solve(A,B)

print("Solution")

print(solution)

print()

print("x =",solution[0])

print("y =",solution[1])

print()


"""
======================================================================
                    Checking Inverse
======================================================================
"""

matrix = np.array([
    [5,2],
    [3,4]
])

inverse = np.linalg.inv(matrix)

print("Original Matrix")

print(matrix)

print()

print("Inverse")

print(inverse)

print()

print("Verification")

print(matrix @ inverse)

print()


"""
======================================================================
                    Singular Matrix
======================================================================
"""

"""
Definition

A Singular Matrix

Determinant = 0

Inverse does not exist.
"""

singular = np.array([
    [2,4],
    [1,2]
])

print("Singular Matrix")

print(singular)

print()

print("Determinant")

print(np.linalg.det(singular))

print()

print("Trying Inverse")

try:

    print(np.linalg.inv(singular))

except np.linalg.LinAlgError:

    print("Inverse does not exist.")

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose

Features

Study Hours

Attendance

Target

Marks

Many Machine Learning algorithms
internally use Linear Algebra.

For example

Linear Regression

Normal Equation

β = (XᵀX)⁻¹ XᵀY

where

X = Feature Matrix

Y = Target

β = Model Parameters
"""

features = np.array([
    [1,2],
    [3,4],
    [5,6]
])

print("Feature Matrix")

print(features)

print()

print("Transpose")

print(features.T)

print()

print("XᵀX")

print(features.T @ features)

print()

"""
======================================================================
                    Interview Questions
======================================================================

1.What is Determinant?

2.When does inverse exist?

3.What is Singular Matrix?

4.Difference between determinant and rank?

5.What is trace?

6.What is matrix norm?

7.What does solve() do?

8.Applications of inverse matrix?

9.Why is Linear Algebra important in ML?

10.Which ML algorithm uses matrix inverse?

======================================================================
                        END OF PART - 2
======================================================================
"""