"""
======================================================================
                    NUMPY RESHAPING ARRAYS
======================================================================
"""

"""
What is Reshaping?
------------------

Reshaping means changing the shape (dimensions) of an array
without changing its data.

For example,

1-D Array

[1 2 3 4 5 6]

can become

2-D Array

[[1 2 3]
 [4 5 6]]

Reshaping is widely used in

- Machine Learning
- Deep Learning
- Computer Vision
- Image Processing
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Creating Sample Array
======================================================================
"""

arr = np.arange(1,13)

print("Original Array")

print(arr)

print()


"""
======================================================================
                    reshape()
======================================================================
"""

"""
Definition

Changes the shape of an array.

Syntax

array.reshape(rows,columns)

Condition

rows * columns = total elements
"""

matrix = arr.reshape(3,4)

print("3 x 4 Matrix")

print(matrix)

print()

matrix = arr.reshape(4,3)

print("4 x 3 Matrix")

print(matrix)

print()


"""
======================================================================
                    Automatic Dimension (-1)
======================================================================
"""

"""
NumPy automatically calculates one dimension.

Syntax

reshape(-1, columns)

or

reshape(rows,-1)
"""

print(arr.reshape(2,-1))

print()

print(arr.reshape(-1,3))

print()

print(arr.reshape(-1,2))

print()


"""
======================================================================
                    flatten()
======================================================================
"""

"""
Definition

Converts a multi-dimensional array into a
one-dimensional array.

Returns a COPY.
"""

matrix = np.array([
    [10,20],
    [30,40]
])

print("Original Matrix")

print(matrix)

print()

flat = matrix.flatten()

print("Flatten")

print(flat)

print()


"""
======================================================================
                    ravel()
======================================================================
"""

"""
Definition

Converts array into one dimension.

Returns a VIEW whenever possible.

More memory efficient than flatten().
"""

print("Ravel")

print(matrix.ravel())

print()


"""
======================================================================
                    resize()
======================================================================
"""

"""
Definition

Changes the size of an array.

Unlike reshape(),

resize() can increase or decrease total elements.

Extra positions are filled with zero.
"""

numbers = np.array([1,2,3,4])

print(numbers)

print()

numbers.resize((2,3))

print(numbers)

print()


"""
======================================================================
                    transpose()
======================================================================
"""

"""
Definition

Converts rows into columns.

Columns become rows.

Syntax

array.T

or

np.transpose(array)
"""

matrix = np.array([
    [1,2,3],
    [4,5,6]
])

print("Original Matrix")

print(matrix)

print()

print("Transpose")

print(matrix.T)

print()


"""
======================================================================
                    expand_dims()
======================================================================
"""

"""
Definition

Adds a new dimension.

Useful while preparing data for
Machine Learning and Deep Learning.
"""

arr = np.array([10,20,30,40])

print(arr)

print()

print("Shape")

print(arr.shape)

print()

new_arr = np.expand_dims(arr,axis=0)

print(new_arr)

print()

print(new_arr.shape)

print()

new_arr = np.expand_dims(arr,axis=1)

print(new_arr)

print()

print(new_arr.shape)

print()


"""
======================================================================
                    squeeze()
======================================================================
"""

"""
Definition

Removes dimensions of size 1.
"""

array = np.array([[[10,20,30]]])

print(array)

print()

print(array.shape)

print()

print(np.squeeze(array))

print()

print(np.squeeze(array).shape)

print()


"""
======================================================================
                    reshape() Examples
======================================================================
"""

numbers = np.arange(1,25)

print(numbers)

print()

print(numbers.reshape(6,4))

print()

print(numbers.reshape(4,6))

print()

print(numbers.reshape(2,3,4))

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose we have

100 Images

Each image has

28 * 28 pixels

Shape

(100,28,28)

Deep Learning models often require

(100,784)

So,

reshape() converts image data into
the required format.
"""

images = np.random.randint(0,255,(5,28,28))

print("Original Shape")

print(images.shape)

print()

flatten_images = images.reshape(5,-1)

print("New Shape")

print(flatten_images.shape)

print()


"""
======================================================================
                    Interview Questions
======================================================================

1. What is reshaping?

2. Difference between reshape() and resize()?

3. Difference between flatten() and ravel()?

4. What does reshape(-1,3) mean?

5. What is transpose()?

6. What is expand_dims()?

7. What is squeeze()?

8. Why is reshaping important in Machine Learning?

9. Can reshape() change total elements?

10. Explain flatten() with an example.


======================================================================
                            END OF FILE
======================================================================
"""