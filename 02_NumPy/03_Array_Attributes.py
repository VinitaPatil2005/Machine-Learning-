"""
======================================================================
                        NUMPY ARRAY ATTRIBUTES
======================================================================
"""

"""
What are Array Attributes?
--------------------------

Array attributes provide important information about a NumPy array.

They help us understand:

- Shape of the array
- Number of elements
- Number of dimensions
- Data type
- Memory usage

These attributes are used in almost every Machine Learning project.
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Creating Sample Arrays
======================================================================
"""

arr1 = np.array([10, 20, 30, 40, 50])

arr2 = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("1-D Array")
print(arr1)

print()

print("2-D Array")
print(arr2)

print()


"""
======================================================================
                    shape
======================================================================
"""

"""
Definition

Returns the dimensions of an array.

Syntax

array.shape

Output

(rows, columns)

For 1-D arrays

(number_of_elements,)
"""

print("Shape of arr1")

print(arr1.shape)

print()

print("Shape of arr2")

print(arr2.shape)

print()


"""
======================================================================
                    size
======================================================================
"""

"""
Definition

Returns the total number of elements in an array.

Syntax

array.size
"""

print("Size of arr1")

print(arr1.size)

print()

print("Size of arr2")

print(arr2.size)

print()


"""
======================================================================
                    ndim
======================================================================
"""

"""
Definition

Returns the number of dimensions.

1-D Array -> 1

2-D Array -> 2

3-D Array -> 3
"""

print("Dimensions of arr1")

print(arr1.ndim)

print()

print("Dimensions of arr2")

print(arr2.ndim)

print()


"""
======================================================================
                    dtype
======================================================================
"""

"""
Definition

Returns the datatype of array elements.

Common Datatypes

int32

int64

float32

float64

bool

str
"""

print("Datatype of arr1")

print(arr1.dtype)

print()

float_array = np.array([1.5, 2.5, 3.5])

print(float_array.dtype)

print()


"""
======================================================================
                    itemsize
======================================================================
"""

"""
Definition

Returns the size (in bytes) occupied by one element.

Syntax

array.itemsize
"""

print("Item Size")

print(arr1.itemsize)

print()


"""
======================================================================
                    nbytes
======================================================================
"""

"""
Definition

Returns total memory occupied by array.

Formula

size × itemsize
"""

print("Total Bytes")

print(arr1.nbytes)

print()

print(arr2.nbytes)

print()


"""
======================================================================
                    T (Transpose)
======================================================================
"""

"""
Definition

Converts rows into columns.

Columns become rows.

Applicable mainly for 2-D arrays.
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
                    astype()
======================================================================
"""

"""
Definition

Converts datatype of an array.

Syntax

array.astype(datatype)
"""

numbers = np.array([10,20,30])

print(numbers.dtype)

print()

float_numbers = numbers.astype(float)

print(float_numbers)

print(float_numbers.dtype)

print()


"""
======================================================================
                    reshape()
======================================================================
"""

"""
Definition

Changes the shape of an array.

Number of elements must remain same.

Syntax

array.reshape(rows,columns)
"""

arr = np.arange(12)

print(arr)

print()

new_array = arr.reshape(3,4)

print(new_array)

print()


"""
======================================================================
                    flatten()
======================================================================
"""

"""
Definition

Converts multi-dimensional array into 1-D array.

Returns a COPY of original array.
"""

matrix = np.array([
    [10,20],
    [30,40]
])

flat = matrix.flatten()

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

It is faster than flatten().
"""

matrix = np.array([
    [5,10],
    [15,20]
])

print(matrix.ravel())

print()


"""
======================================================================
                    REAL WORLD EXAMPLE
======================================================================

Suppose we have a dataset

200 Students

5 Features

Shape

(200,5)

Meaning

Rows -> Students

Columns -> Features

Total values

200 * 5 = 1000

NumPy attributes help us inspect datasets before training ML models.
"""

dataset = np.random.randint(1,100,(200,5))

print("Dataset Shape")

print(dataset.shape)

print()

print("Dataset Size")

print(dataset.size)

print()

print("Dataset Dimensions")

print(dataset.ndim)

print()



"""
======================================================================
                    INTERVIEW QUESTIONS
======================================================================

1. What is shape?

2. Difference between shape and size?

3. What does ndim return?

4. What is dtype?

5. Difference between flatten() and ravel()?

6. Difference between reshape() and transpose()?

7. What is itemsize?

8. What is nbytes?

9. What does astype() do?

10. Why are array attributes important in Machine Learning?


======================================================================
                            END OF FILE
======================================================================
"""