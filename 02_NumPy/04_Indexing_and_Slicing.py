"""
======================================================================
                    NUMPY INDEXING AND SLICING
======================================================================
"""

"""
What is Indexing?
-----------------

Indexing is used to access a particular element from an array.

Python uses Zero-Based Indexing.

Example

Index : 0   1   2   3   4
Array : 10  20  30  40  50

arr[0] = 10

arr[2] = 30

arr[4] = 50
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

arr = np.array([10,20,30,40,50])

matrix = np.array([
    [10,20,30],
    [40,50,60],
    [70,80,90]
])

print("1-D Array")
print(arr)

print()

print("2-D Array")
print(matrix)

print()


"""
======================================================================
                    Positive Indexing
======================================================================
"""

"""
Positive indexing starts from 0.

0 1 2 3 4
"""

print("First Element")

print(arr[0])

print()

print("Third Element")

print(arr[2])

print()

print("Last Element")

print(arr[4])

print()


"""
======================================================================
                    Negative Indexing
======================================================================
"""

"""
Negative indexing starts from the end.

-5 -4 -3 -2 -1
"""

print("Last Element")

print(arr[-1])

print()

print("Second Last")

print(arr[-2])

print()

print("Third Last")

print(arr[-3])

print()


"""
======================================================================
                    2-D Indexing
======================================================================
"""

"""
Syntax

array[row,column]

Remember

Rows start from 0

Columns start from 0
"""

print(matrix)

print()

print("First Element")

print(matrix[0,0])

print()

print("50")

print(matrix[1,1])

print()

print("90")

print(matrix[2,2])

print()

print("80")

print(matrix[2,1])

print()


"""
======================================================================
                    Slicing in 1-D Array
======================================================================
"""

"""
Syntax

array[start:stop]

Stop is excluded.
"""

print(arr)

print()

print("First Three Elements")

print(arr[0:3])

print()

print("Middle Elements")

print(arr[1:4])

print()

print("Last Two Elements")

print(arr[3:5])

print()

print("Without Start")

print(arr[:3])

print()

print("Without Stop")

print(arr[2:])

print()

print("Complete Array")

print(arr[:])

print()


"""
======================================================================
                    Step Slicing
======================================================================
"""

"""
Syntax

array[start:stop:step]
"""

numbers = np.arange(1,21)

print(numbers)

print()

print("Every Second Number")

print(numbers[::2])

print()

print("Every Third Number")

print(numbers[::3])

print()

print("Reverse Array")

print(numbers[::-1])

print()


"""
======================================================================
                    Slicing in 2-D Arrays
======================================================================
"""

print(matrix)

print()

print("First Row")

print(matrix[0])

print()

print("Second Row")

print(matrix[1])

print()

print("Third Row")

print(matrix[2])

print()

print("First Column")

print(matrix[:,0])

print()

print("Second Column")

print(matrix[:,1])

print()

print("Third Column")

print(matrix[:,2])

print()

print("First Two Rows")

print(matrix[:2])

print()

print("Last Two Rows")

print(matrix[1:])

print()

print("Top Left 2x2 Matrix")

print(matrix[:2,:2])

print()

print("Bottom Right 2x2 Matrix")

print(matrix[1:,1:])

print()


"""
======================================================================
                    Fancy Indexing
======================================================================
"""

"""
Fancy indexing allows selecting multiple elements using a list.
"""

arr = np.array([10,20,30,40,50,60])

print(arr)

print()

print(arr[[0,2,4]])

print()

print(arr[[1,3,5]])

print()


"""
======================================================================
                    Boolean Indexing
======================================================================
"""

"""
Very important for Machine Learning.

Used for filtering datasets.
"""

marks = np.array([45,80,67,91,32,75])

print(marks)

print()

print("Marks Greater Than 50")

print(marks[marks>50])

print()

print("Marks Less Than 50")

print(marks[marks<50])

print()

print("Marks Equal To 75")

print(marks[marks==75])

print()


"""
======================================================================
                    Modifying Elements
======================================================================
"""

arr = np.array([10,20,30,40,50])

print(arr)

print()

arr[2] = 300

print(arr)

print()

arr[0:2] = [100,200]

print(arr)

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose this is a student dataset.

Columns

0 -> Roll No

1 -> Marks

2 -> Attendance

We can easily extract required information.
"""

students = np.array([
    [101,85,92],
    [102,76,88],
    [103,91,95],
    [104,69,80]
])

print(students)

print()

print("Marks Column")

print(students[:,1])

print()

print("Attendance Column")

print(students[:,2])

print()

print("First Two Students")

print(students[:2])

print()

print("Students Scoring Above 80")

print(students[students[:,1] > 80])

print()


"""
======================================================================
                    Interview Questions
======================================================================

1. What is indexing?

2. Difference between indexing and slicing?

3. What is negative indexing?

4. Explain slicing syntax.

5. What is fancy indexing?

6. What is boolean indexing?

7. How do you access a column?

8. How do you reverse an array?

9. How do you modify array elements?

10. Why is boolean indexing important in Machine Learning?

======================================================================
                            END OF FILE
======================================================================
"""