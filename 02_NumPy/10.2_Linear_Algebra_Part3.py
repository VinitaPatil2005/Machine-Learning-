"""
======================================================================
                    NUMPY LINEAR ALGEBRA
                            PART - 3
======================================================================
"""

"""
Topics Covered

- Eigenvalues
- Eigenvectors
- Matrix Power
- Pseudo Inverse
- Singular Value Decomposition (SVD)
- Machine Learning Applications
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
    [4,2],
    [1,3]
])

print("Matrix")

print(A)

print()


"""
======================================================================
                    Eigenvalues
======================================================================
"""

"""
Definition

Eigenvalues are special numbers associated with a matrix.

They represent how much data stretches or shrinks
along a particular direction.

Syntax

np.linalg.eig()
"""

eigen_values, eigen_vectors = np.linalg.eig(A)

print("Eigen Values")

print(eigen_values)

print()


"""
======================================================================
                    Eigenvectors
======================================================================
"""

"""
Definition

Eigenvectors represent directions
that remain unchanged after transformation.
"""

print("Eigen Vectors")

print(eigen_vectors)

print()


"""
======================================================================
                    Matrix Power
======================================================================
"""

"""
Raises matrix to a given power.

Syntax

np.linalg.matrix_power(matrix,n)
"""

print("Square")

print(np.linalg.matrix_power(A,2))

print()

print("Cube")

print(np.linalg.matrix_power(A,3))

print()


"""
======================================================================
                    Matrix Norm
======================================================================
"""

"""
Norm measures the magnitude
or length of a matrix.

Common Types

Frobenius Norm

L1 Norm

L2 Norm
"""

print("Frobenius Norm")

print(np.linalg.norm(A))

print()

print("L1 Norm")

print(np.linalg.norm(A,1))

print()

print("Infinity Norm")

print(np.linalg.norm(A,np.inf))

print()


"""
======================================================================
                    Pseudo Inverse
======================================================================
"""

"""
Definition

Pseudo Inverse is used when

Matrix is NOT square

or

Inverse does not exist.

Syntax

np.linalg.pinv()
"""

matrix = np.array([
    [1,2],
    [3,4],
    [5,6]
])

print("Matrix")

print(matrix)

print()

print("Pseudo Inverse")

print(np.linalg.pinv(matrix))

print()


"""
======================================================================
                    Singular Value Decomposition (SVD)
======================================================================
"""

"""
Definition

SVD decomposes a matrix into

A = U Σ Vᵀ

Used in

- PCA
- Recommendation Systems
- Image Compression
- NLP
"""

U,S,V = np.linalg.svd(A)

print("Matrix U")

print(U)

print()

print("Singular Values")

print(S)

print()

print("Matrix V")

print(V)

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose

Student Marks Dataset

Rows

Students

Columns

Subjects
"""

marks = np.array([
    [85,90,78],
    [75,88,91],
    [95,84,87],
    [68,72,80]
])

print("Marks")

print(marks)

print()

print("Covariance Matrix")

cov = np.cov(marks.T)

print(cov)

print()

print("Eigen Values")

values, vectors = np.linalg.eig(cov)

print(values)

print()

print("Eigen Vectors")

print(vectors)

print()


"""
======================================================================
                    Machine Learning Applications
======================================================================

Linear Algebra is used in

- Linear Regression
- Logistic Regression
- Principal Component Analysis (PCA)
- Neural Networks
- Image Processing
- Computer Vision
- Recommendation Systems
- Deep Learning

Without Linear Algebra,
Machine Learning cannot work.
"""


"""
======================================================================
                    Interview Questions
======================================================================

1.

What are Eigenvalues?

2.

What are Eigenvectors?

3.

Difference between Inverse and Pseudo Inverse?

4.

Applications of Eigenvalues?

5.

What is SVD?

6.

Where is SVD used?

7.

Difference between Inverse and Pseudo Inverse?

8.

What is Matrix Norm?

9.

Why is Linear Algebra important in ML?

10.

Which ML algorithms use Eigenvalues?

======================================================================
                        END OF FILE
======================================================================
"""