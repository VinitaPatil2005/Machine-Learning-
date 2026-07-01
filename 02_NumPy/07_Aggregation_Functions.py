"""
======================================================================
                    NUMPY AGGREGATION FUNCTIONS
======================================================================
"""

"""
What are Aggregation Functions?
-------------------------------

Aggregation Functions are used to summarize data.

Instead of looking at every element individually,
they return a single value that represents the dataset.

Examples

- Sum
- Average
- Maximum
- Minimum
- Standard Deviation
- Variance

Aggregation functions are widely used in:

- Data Analysis
- Machine Learning
- Statistics
- Deep Learning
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

marks = np.array([75,82,91,67,88,95,73])

print("Marks")

print(marks)

print()


"""
======================================================================
                    Sum
======================================================================
"""

"""
Returns the total sum of all elements.

Syntax

np.sum(array)
"""

print("Sum")

print(np.sum(marks))

print()


"""
======================================================================
                    Mean (Average)
======================================================================
"""

"""
Returns the average value.

Formula

Sum / Number of Elements
"""

print("Average")

print(np.mean(marks))

print()


"""
======================================================================
                    Median
======================================================================
"""

"""
Returns the middle value after sorting.

Useful when data contains outliers.
"""

print("Median")

print(np.median(marks))

print()


"""
======================================================================
                    Maximum
======================================================================
"""

print("Maximum")

print(np.max(marks))

print()


"""
======================================================================
                    Minimum
======================================================================
"""

print("Minimum")

print(np.min(marks))

print()


"""
======================================================================
                    Standard Deviation
======================================================================
"""

"""
Measures how much values vary from the mean.

Small Standard Deviation

-> Values are close together.

Large Standard Deviation

-> Values are spread apart.
"""

print("Standard Deviation")

print(np.std(marks))

print()


"""
======================================================================
                    Variance
======================================================================
"""

"""
Variance is the square of Standard Deviation.
"""

print("Variance")

print(np.var(marks))

print()


"""
======================================================================
                    Product
======================================================================
"""

"""
Multiplies all elements.
"""

numbers = np.array([2,3,4])

print(numbers)

print()

print("Product")

print(np.prod(numbers))

print()


"""
======================================================================
                    Cumulative Sum
======================================================================
"""

"""
Each element becomes the running total.
"""

sales = np.array([1000,1200,900,1500])

print(sales)

print()

print("Cumulative Sum")

print(np.cumsum(sales))

print()


"""
======================================================================
                    Cumulative Product
======================================================================
"""

numbers = np.array([2,3,4,5])

print(numbers)

print()

print(np.cumprod(numbers))

print()


"""
======================================================================
                    Percentile
======================================================================
"""

"""
Returns the specified percentile.

Common Percentiles

25

50

75
"""

print("25th Percentile")

print(np.percentile(marks,25))

print()

print("50th Percentile")

print(np.percentile(marks,50))

print()

print("75th Percentile")

print(np.percentile(marks,75))

print()


"""
======================================================================
                    Quantile
======================================================================
"""

"""
Quantile ranges from 0 to 1.
"""

print("25% Quantile")

print(np.quantile(marks,0.25))

print()

print("50% Quantile")

print(np.quantile(marks,0.50))

print()

print("75% Quantile")

print(np.quantile(marks,0.75))

print()


"""
======================================================================
                    Axis
======================================================================
"""

"""
Aggregation can be performed row-wise or column-wise.

axis=0

Column-wise

axis=1

Row-wise
"""

matrix = np.array([
    [10,20,30],
    [40,50,60],
    [70,80,90]
])

print(matrix)

print()

print("Column Sum")

print(np.sum(matrix,axis=0))

print()

print("Row Sum")

print(np.sum(matrix,axis=1))

print()

print("Column Mean")

print(np.mean(matrix,axis=0))

print()

print("Row Mean")

print(np.mean(matrix,axis=1))

print()


"""
======================================================================
                    Argmax
======================================================================
"""

"""
Returns index of largest value.
"""

print(marks)

print()

print("Index of Maximum")

print(np.argmax(marks))

print()


"""
======================================================================
                    Argmin
======================================================================
"""

"""
Returns index of smallest value.
"""

print("Index of Minimum")

print(np.argmin(marks))

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose these are monthly sales.

We want

- Total Sales
- Average Sales
- Best Month
- Lowest Month
"""

sales = np.array([42000,39000,51000,48000,45000])

print("Sales")

print(sales)

print()

print("Total Sales")

print(np.sum(sales))

print()

print("Average Sales")

print(np.mean(sales))

print()

print("Highest Sales")

print(np.max(sales))

print()

print("Lowest Sales")

print(np.min(sales))

print()


"""
======================================================================
                    Interview Questions
======================================================================

1. What is aggregation?

2. Difference between mean and median?

3. What is standard deviation?

4. Difference between variance and standard deviation?

5. What is percentile?

6. Difference between percentile and quantile?

7. What does axis=0 mean?

8. What does axis=1 mean?

9. Difference between max() and argmax()?

10. Applications of aggregation functions in Machine Learning?

======================================================================
                            END OF FILE
======================================================================

"""