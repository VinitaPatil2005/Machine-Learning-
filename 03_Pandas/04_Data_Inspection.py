"""
===========================================================================
                        DATA INSPECTION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Pandas
# ==========================================================================

import pandas as pd

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print(df)

print()


"""
===========================================================================
                        WHY DATA INSPECTION?
===========================================================================

Before cleaning or analyzing a dataset, we should understand it.

Questions to ask

- How many rows?
- How many columns?
- Which columns contain missing values?
- What are the data types?
- Numerical or Categorical?

This process is called Data Inspection.

===========================================================================
                        head()
===========================================================================

Returns first 5 rows.

Syntax

df.head()
"""

print("="*70)

print("FIRST FIVE ROWS")

print("="*70)

print(df.head())

print()


"""
===========================================================================
                        tail()
===========================================================================

Returns last 5 rows.
"""

print("="*70)

print("LAST FIVE ROWS")

print("="*70)

print(df.tail())

print()


"""
===========================================================================
                        sample()
===========================================================================

Returns random rows.

Useful for checking large datasets.
"""

print(df.sample(5))

print()


"""
===========================================================================
                        shape
===========================================================================

Returns

(rows,columns)
"""

print("Shape")

print(df.shape)

print()


"""
===========================================================================
                        size
===========================================================================

Total number of values.
"""

print("Size")

print(df.size)

print()


"""
===========================================================================
                        ndim
===========================================================================

Number of dimensions.
"""

print("Dimensions")

print(df.ndim)

print()


"""
===========================================================================
                        columns
===========================================================================

Returns all column names.
"""

print(df.columns)

print()


"""
===========================================================================
                        index
===========================================================================

Returns row index.
"""

print(df.index)

print()


"""
===========================================================================
                        dtypes
===========================================================================

Returns datatype of every column.
"""

print(df.dtypes)

print()


"""
===========================================================================
                        info()
===========================================================================

Most important function.

Returns

- Total Rows
- Missing Values
- Data Types
- Memory Usage
"""

print(df.info())

print()


"""
===========================================================================
                        describe()
===========================================================================

Summary of numerical columns.

Returns
Mean, Median, Std, Min, Max, Quartiles

"""

print(df.describe())

print()


"""
===========================================================================
                        describe(include="object")
===========================================================================

Summary of categorical columns.
"""

print(df.describe(include="object"))

print()


"""
===========================================================================
                        value_counts()
===========================================================================

Counts frequency of values.
"""

print(df["Sex"].value_counts())

print()


print(df["Pclass"].value_counts())

print()


"""
===========================================================================
                        unique()
===========================================================================

Returns unique values.
"""

print(df["Embarked"].unique())

print()


"""
===========================================================================
                        nunique()
===========================================================================

Returns number of unique values.
"""

print(df.nunique())

print()


"""
===========================================================================
                        MEMORY USAGE
===========================================================================

Shows memory consumed by each column.
"""

print(df.memory_usage())

print()


"""
===========================================================================
                        REAL WORLD EXAMPLE
===========================================================================

Suppose company gives you

5 Million Customer Records.

Before cleaning,

First Step

↓

Data Inspection

Only after understanding the dataset,

we clean it.

===========================================================================
                        INTERVIEW QUESTIONS
===========================================================================

1.Difference between head() and sample()?
2.Difference between shape and size?
3.What does info() return?
4.Difference between info() and describe()?
5.What is value_counts()?
6.Difference between unique() and nunique()?
7.Which function checks missing values quickly?
8.Why inspect data before cleaning?
9.What does ndim return?
10.Most important Pandas inspection function?

===========================================================================
"""