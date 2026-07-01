"""
======================================================================
                    NUMPY LINEAR ALGEBRA
                            PART - 1
======================================================================
"""

"""
What is Linear Algebra?
-----------------------

Linear Algebra is the branch of mathematics that deals with

- Vectors
- Matrices
- Matrix Operations

Almost every Machine Learning algorithm uses Linear Algebra.

Applications

- Linear Regression
- Logistic Regression
- PCA
- Neural Networks
- Deep Learning
- Computer Vision
- Recommendation Systems
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Creating Matrices
======================================================================
"""

A = np.array([
    [1,2],
    [3,4]
])

B = np.array([
    [5,6],
    [7,8]
])

print("Matrix A")
print(A)

print()

print("Matrix B")
print(B)

print()


"""
======================================================================
                    Matrix Addition
======================================================================
"""

"""
Rule

Both matrices must have same dimensions.
"""

print("A + B")

print(A+B)

print()


"""
======================================================================
                    Matrix Subtraction
======================================================================
"""

print("A - B")

print(A-B)

print()


"""
======================================================================
                    Element-wise Multiplication
======================================================================
"""

"""
IMPORTANT

* operator performs element-wise multiplication.

It is NOT matrix multiplication.
"""

print("Element-wise Multiplication")

print(A*B)

print()


"""
======================================================================
                    Dot Product
======================================================================
"""

"""
Definition

Dot Product multiplies rows of first matrix
with columns of second matrix.

Syntax

np.dot(A,B)
"""

print("Dot Product")

print(np.dot(A,B))

print()


"""
======================================================================
                    Matrix Multiplication
======================================================================
"""

"""
Syntax

np.matmul(A,B)

OR

A @ B
"""

print("Matrix Multiplication")

print(np.matmul(A,B))

print()

print("Using @ Operator")

print(A@B)

print()


"""
======================================================================
                    Difference between
                * and Matrix Multiplication
======================================================================

Example

A

1 2
3 4

B

5 6
7 8

A*B

1*5   2*6

3*7   4*8

Result

5 12
21 32

------------------------------------

A@B

1*5 + 2*7

1*6 + 2*8

3*5 + 4*7

3*6 + 4*8

Result

19 22

43 50
"""

print("A * B")

print(A*B)

print()

print("A @ B")

print(A@B)

print()


"""
======================================================================
                    Matrix Transpose
======================================================================
"""

"""
Definition

Rows become Columns.

Columns become Rows.
"""

print("Original Matrix")

print(A)

print()

print("Transpose")

print(A.T)

print()

print(np.transpose(A))

print()


"""
======================================================================
                    Identity Matrix
======================================================================
"""

"""
Identity Matrix

Diagonal = 1

Others = 0

Multiplying by Identity Matrix
does not change matrix.
"""

I = np.identity(3)

print(I)

print()

C = np.array([
    [2,3,4],
    [5,6,7],
    [8,9,1]
])

print("Matrix")

print(C)

print()

print("C x I")

print(C@I)

print()


"""
======================================================================
                    Matrix Power
======================================================================
"""

"""
Raises matrix to given power.

Syntax

np.linalg.matrix_power(matrix,power)
"""

matrix = np.array([
    [1,2],
    [3,4]
])

print(matrix)

print()

print("Square")

print(np.linalg.matrix_power(matrix,2))

print()

print("Cube")

print(np.linalg.matrix_power(matrix,3))

print()


"""
======================================================================
                    Dot Product of Vectors
======================================================================
"""

vector1 = np.array([1,2,3])

vector2 = np.array([4,5,6])

print(vector1)

print()

print(vector2)

print()

print("Dot Product")

print(np.dot(vector1,vector2))

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose

Rows

Students

Columns

Subjects

Every row represents one student.

Every column represents one subject.
"""

marks = np.array([
    [85,90,78],
    [75,88,91],
    [92,84,89]
])

print(marks)

print()

print("Transpose")

print(marks.T)

print()

print("Student-wise Total")

print(np.sum(marks,axis=1))

print()

print("Subject-wise Total")

print(np.sum(marks,axis=0))

print()

"""
======================================================================
                    Interview Questions
======================================================================

1. What is Linear Algebra?

2. Difference between Dot Product and Matrix Multiplication?

3. Difference between * and @ ?

4. What is transpose?

5. What is Identity Matrix?

6. What is matrix_power()?

7. Explain matrix multiplication.

8. Why is Linear Algebra important in ML?

9. Applications of transpose?

10. Which operator is used for matrix multiplication?

======================================================================
                        END OF PART - 1
======================================================================
"""