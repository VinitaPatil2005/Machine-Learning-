"""
======================================================================
                        NUMPY ARRAY OPERATIONS
======================================================================
"""

"""
What are Array Operations?
--------------------------

Array operations allow us to perform mathematical and logical
operations directly on NumPy arrays.

Unlike Python lists, NumPy performs operations element-wise.

This feature is called Vectorization.

Advantages

- Faster execution
- Less code
- Better performance
- Used in Machine Learning
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Creating Arrays
======================================================================
"""

a = np.array([10,20,30,40,50])

b = np.array([2,4,6,8,10])

print("Array A")
print(a)

print()

print("Array B")
print(b)

print()


"""
======================================================================
                    Addition
======================================================================
"""

"""
Syntax

array1 + array2

Element-wise addition.
"""

print("Addition")

print(a+b)

print()


"""
======================================================================
                    Subtraction
======================================================================
"""

print("Subtraction")

print(a-b)

print()


"""
======================================================================
                    Multiplication
======================================================================
"""

"""
Element-wise multiplication.

Not matrix multiplication.
"""

print("Multiplication")

print(a*b)

print()


"""
======================================================================
                    Division
======================================================================
"""

print("Division")

print(a/b)

print()


"""
======================================================================
                    Floor Division
======================================================================
"""

"""
Returns quotient without decimal.
"""

print("Floor Division")

print(a//b)

print()


"""
======================================================================
                    Modulus
======================================================================
"""

"""
Returns remainder.
"""

print("Modulus")

print(a%b)

print()


"""
======================================================================
                    Power
======================================================================
"""

"""
Raises elements to given power.
"""

print("Power")

print(a**2)

print()

print(b**3)

print()


"""
======================================================================
                    Scalar Operations
======================================================================
"""

"""
NumPy can perform operations with a single value.

Called Scalar Broadcasting.
"""

print("Add 100")

print(a+100)

print()

print("Multiply by 5")

print(a*5)

print()

print("Divide by 10")

print(a/10)

print()


"""
======================================================================
                    Comparison Operators
======================================================================
"""

"""
Returns Boolean values.
"""

print(a)

print()

print("Greater Than 25")

print(a>25)

print()

print("Less Than 30")

print(a<30)

print()

print("Equal To 40")

print(a==40)

print()

print("Not Equal To 20")

print(a!=20)

print()


"""
======================================================================
                    Logical Operations
======================================================================
"""

"""
Used for combining conditions.
"""

print("Greater than 20 AND Less than 50")

print((a>20) & (a<50))

print()

print("Greater than 40 OR Equal to 10")

print((a>40) | (a==10))

print()

print("NOT")

print(~(a>20))

print()


"""
======================================================================
                    Broadcasting
======================================================================
"""

"""
Definition

Broadcasting means NumPy automatically matches array sizes
when possible.

Example
"""

matrix = np.array([
    [10,20,30],
    [40,50,60]
])

print("Original Matrix")

print(matrix)

print()

print("Adding 10")

print(matrix+10)

print()

print("Multiply by 2")

print(matrix*2)

print()


"""
======================================================================
                    Broadcasting with Arrays
======================================================================
"""

row = np.array([1,2,3])

print("Matrix")

print(matrix)

print()

print("Row")

print(row)

print()

print("Result")

print(matrix+row)

print()


"""
======================================================================
                    Vectorization
======================================================================
"""

"""
Definition

Performing operations on the entire array without loops.

Advantages

- Faster
- Cleaner Code
- Preferred in Machine Learning
"""

marks = np.array([65,72,81,90,55])

print("Original Marks")

print(marks)

print()

marks = marks + 5

print("Grace Marks Added")

print(marks)

print()


"""
======================================================================
                    Absolute Value
======================================================================
"""

numbers = np.array([-10,-5,8,-12,20])

print(numbers)

print()

print(np.abs(numbers))

print()


"""
======================================================================
                    Square Root
======================================================================
"""

print(np.sqrt(a))

print()


"""
======================================================================
                    Square
======================================================================
"""

print(np.square(a))

print()


"""
======================================================================
                    Exponential
======================================================================
"""

print(np.exp(np.array([1,2,3])))

print()


"""
======================================================================
                    Logarithm
======================================================================
"""

print(np.log(np.array([1,2,3,4])))

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose employee salaries increase by ₹5000.

Instead of using loops,

NumPy can update all salaries instantly.
"""

salary = np.array([25000,32000,28000,41000])

print("Old Salary")

print(salary)

print()

salary = salary + 5000

print("New Salary")

print(salary)

print()


"""
======================================================================
                    Interview Questions
======================================================================

1. What is vectorization?

2. Why is NumPy faster?

3. What is broadcasting?

4. Difference between scalar operation and broadcasting?

5. Difference between Python List addition and NumPy addition?

6. Difference between * and matrix multiplication?

7. How do comparison operators work?

8. Why use logical operators?

9. What is np.square()?

10. Explain broadcasting with an example.


======================================================================
                            END OF FILE
======================================================================
"""