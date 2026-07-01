"""
======================================================================
                        NUMPY ARRAY CREATION
======================================================================
"""

"""
What is Array Creation?
-----------------------

Array creation means creating NumPy arrays in different ways.

NumPy provides many built-in functions to create arrays efficiently.

Why do we need different methods?

- Faster than manually typing values
- Useful while creating datasets
- Used in Machine Learning
- Saves coding time
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    np.array()
======================================================================
"""

"""
Creates a NumPy array from a Python list, tuple, or other iterable.

Syntax:

np.array(object)

Example:
"""

arr = np.array([10, 20, 30, 40, 50])

print("Array")
print(arr)

print("Type")
print(type(arr))

print()


"""
======================================================================
                    np.zeros()
======================================================================
"""

"""
Creates an array filled with zeros.

Syntax:

np.zeros(shape)

Useful for:

• Initializing weights
• Placeholder arrays
• Machine Learning
"""

arr = np.zeros(5)

print("1-D Zero Array")
print(arr)

print()

arr = np.zeros((3,4))

print("2-D Zero Array")
print(arr)

print()


"""
======================================================================
                    np.ones()
======================================================================
"""

"""
Creates an array filled with ones.

Syntax:

np.ones(shape)

Useful in:

• Neural Networks
• Matrix Operations
"""

arr = np.ones(5)

print("1-D Ones Array")
print(arr)

print()

arr = np.ones((2,3))
print("2-D Ones Array")
print(arr)

print()


"""
======================================================================
                    np.empty()
======================================================================
"""

"""
Creates an empty array.

IMPORTANT:

It DOES NOT initialize values.

The values are random garbage values already present in memory.

Syntax:

np.empty(shape)
"""

arr = np.empty(5)

print("1-D Empty Array")
print(arr)

print()

arr = np.empty((2,3))

print("2-D Empty Array")
print(arr)

print()


"""
======================================================================
                    np.arange()
======================================================================
"""

"""
Works similar to Python range().

Syntax:

np.arange(start, stop, step)

stop value is excluded.
"""

arr = np.arange(10)

print("1-D Array using np.arange()")
print(arr)

print()

arr = np.arange(5,15)

print("1-D Array with start and stop")
print(arr)

print()

arr = np.arange(2,20,2)

print("1-D Array with start, stop, and step")
print(arr)

print()


"""
======================================================================
                    np.linspace()
======================================================================
"""

"""
Creates equally spaced numbers.

Syntax:

np.linspace(start, stop, number_of_values)

Unlike arange(), stop value is included.
"""

arr = np.linspace(0,10,5)

print("1-D Array using np.linspace()")
print(arr)

print()

arr = np.linspace(1,100,10)

print("1-D Array with start and stop")
print(arr)

print()


"""
======================================================================
                    np.eye()
======================================================================
"""

"""
Creates an Identity Matrix.

Diagonal values are 1.

Remaining values are 0.
"""

arr = np.eye(3)

print("3x3 Identity Matrix")
print(arr)

print()

arr = np.eye(4)

print("4x4 Identity Matrix")
print(arr)

print()


"""
======================================================================
                    np.identity()
======================================================================
"""

"""
Another way to create an Identity Matrix.
"""

arr = np.identity(5)

print("5x5 Identity Matrix")
print(arr)

print()


"""
======================================================================
                    np.full()
======================================================================
"""

"""
Creates an array filled with a specific value.

Syntax:

np.full(shape,value)
"""

arr = np.full(5,100)

print("1-D Full Array")

print(arr)

print()

arr = np.full((3,3),7)

print("2-D Full Array")
print(arr)

print()


"""
======================================================================
                    np.diag()
======================================================================
"""

"""
Creates a diagonal matrix.

Syntax:

np.diag(list)
"""

arr = np.diag([10,20,30,40])

print("Diagonal Matrix")
print(arr)

print()


"""
======================================================================
                    np.random.rand()
======================================================================
"""

"""
Generates random decimal numbers between 0 and 1.
"""

arr = np.random.rand(5)

print("1-D Random Array")
print(arr)

print()

arr = np.random.rand(3,4)

print("2-D Random Array")
print(arr)

print()


"""
======================================================================
                    np.random.randint()
======================================================================
"""

"""
Generates random integers.

Syntax:

np.random.randint(start, stop, size)
"""

arr = np.random.randint(1,10,5)

print("1-D Random Integer Array")
print(arr)

print()

arr = np.random.randint(100,999,(3,4))

print("2-D Random Integer Array")
print(arr)

print()


"""
======================================================================
                    DATA TYPE SPECIFICATION
======================================================================
"""

"""
We can specify datatype while creating arrays.
"""

arr = np.array([1,2,3],dtype=float)

print("Array with float datatype")
print(arr)

print("Data type:")
print(arr.dtype)

print()

arr = np.array([1,2,3],dtype=int)

print("Array with int datatype")
print(arr)

print("Data type:")
print(arr.dtype)

print()


"""
======================================================================
                    REAL WORLD EXAMPLE
======================================================================

Suppose we want to initialize marks of 50 students.

Instead of writing

[0,0,0,0,0,0....]

we simply use

np.zeros(50)

Similarly,

A neural network weight matrix can be initialized using

np.random.rand()

Identity matrices are used in Linear Algebra and Machine Learning.
"""

students = np.zeros(10)

print("Student Marks")

print(students)

print()


"""
======================================================================
                    INTERVIEW QUESTIONS
======================================================================

1. Difference between np.zeros() and np.ones()?

2. Difference between np.arange() and np.linspace()?

3. Difference between np.eye() and np.identity()?

4. What is np.full()?

5. Why do we use np.random.rand()?

6. What is np.empty()?

7. Why does np.empty() contain garbage values?

8. Which function creates an identity matrix?

9. How do you specify datatype in NumPy?

10. Which array creation method is most used in Machine Learning?


======================================================================
                            END OF FILE
======================================================================
"""