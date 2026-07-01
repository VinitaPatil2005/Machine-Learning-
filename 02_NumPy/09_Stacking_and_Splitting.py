"""
======================================================================
                NUMPY STACKING AND SPLITTING
======================================================================
"""

"""
What is Stacking?
-----------------

Stacking means combining two or more arrays into one array.

NumPy provides different functions for stacking arrays.

They are widely used in

- Data Preprocessing
- Feature Engineering
- Machine Learning
- Image Processing
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Sample Arrays
======================================================================
"""

a = np.array([10,20,30])

b = np.array([40,50,60])

print("Array A")
print(a)

print()

print("Array B")
print(b)

print()


"""
======================================================================
                    Horizontal Stacking
======================================================================
"""

"""
Definition

Joins arrays horizontally.

Syntax

np.hstack((a,b))
"""

result = np.hstack((a,b))

print("Horizontal Stack")

print(result)

print()


"""
======================================================================
                    Vertical Stacking
======================================================================
"""

"""
Definition

Joins arrays vertically.

Syntax

np.vstack((a,b))
"""

result = np.vstack((a,b))

print("Vertical Stack")

print(result)

print()


"""
======================================================================
                    Column Stack
======================================================================
"""

"""
Definition

Combines 1-D arrays as columns.
"""

result = np.column_stack((a,b))

print("Column Stack")

print(result)

print()


"""
======================================================================
                    Row Stack
======================================================================
"""

"""
Same as vstack().
"""

result = np.row_stack((a,b))

print(result)

print()


"""
======================================================================
                    concatenate()
======================================================================
"""

"""
Definition

General function for joining arrays.

Syntax

np.concatenate((a,b))
"""

result = np.concatenate((a,b))

print(result)

print()


"""
======================================================================
                    concatenate() using axis
======================================================================
"""

matrix1 = np.array([
    [1,2],
    [3,4]
])

matrix2 = np.array([
    [5,6],
    [7,8]
])

print("Matrix 1")

print(matrix1)

print()

print("Matrix 2")

print(matrix2)

print()

print("Axis = 0")

print(np.concatenate((matrix1,matrix2),axis=0))

print()

print("Axis = 1")

print(np.concatenate((matrix1,matrix2),axis=1))

print()


"""
======================================================================
                    SPLITTING ARRAYS
======================================================================
"""

"""
Definition

Splitting divides one array into multiple arrays.
"""

numbers = np.arange(1,13)

print(numbers)

print()


"""
======================================================================
                    split()
======================================================================
"""

"""
Syntax

np.split(array,parts)
"""

result = np.split(numbers,3)

print(result)

print()


"""
======================================================================
                    hsplit()
======================================================================
"""

matrix = np.array([
    [10,20,30,40],
    [50,60,70,80]
])

print(matrix)

print()

result = np.hsplit(matrix,2)

print(result)

print()


"""
======================================================================
                    vsplit()
======================================================================
"""

matrix = np.array([
    [10,20],
    [30,40],
    [50,60],
    [70,80]
])

print(matrix)

print()

result = np.vsplit(matrix,2)

print(result)

print()


"""
======================================================================
                    array_split()
======================================================================
"""

"""
Unlike split(),

array_split()

can divide unevenly.
"""

numbers = np.arange(1,11)

print(numbers)

print()

result = np.array_split(numbers,3)

print(result)

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose

Student Personal Details

and

Student Marks

are stored separately.

They can be combined using column_stack().
"""

roll = np.array([101,102,103,104])

marks = np.array([85,92,76,88])

students = np.column_stack((roll,marks))

print(students)

print()

"""
======================================================================
                    Interview Questions
======================================================================

1. What is stacking?

2. Difference between hstack() and vstack()?

3. Difference between concatenate() and stack()?

4. Difference between split() and array_split()?

5. What is column_stack()?

6. What is row_stack()?

7. What does axis=0 mean?

8. What does axis=1 mean?

9. Why is stacking used in ML?

10. Why do we use splitting?

======================================================================
                            END OF FILE
======================================================================
"""