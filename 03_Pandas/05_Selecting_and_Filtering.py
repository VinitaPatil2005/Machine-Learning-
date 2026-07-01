"""
===========================================================================
                    SELECTING AND FILTERING DATA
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
# Read Titanic Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print(df.head())

print()


"""
===========================================================================
                    SELECT SINGLE COLUMN
===========================================================================

Returns a Series.
"""

print("="*70)
print("NAME COLUMN")
print("="*70)

print(df["Name"])

print()


"""
===========================================================================
                    SELECT MULTIPLE COLUMNS
===========================================================================

Returns a DataFrame.
"""

print(df[["Name","Age","Fare"]])

print()


"""
===========================================================================
                    SELECT USING loc[]
===========================================================================

loc[]

Label-based indexing.

Syntax

df.loc[row,column]
"""

print("="*70)
print("FIRST FIVE ROWS")
print("="*70)

print(df.loc[0:4])

print()

print(df.loc[0:4,["Name","Age","Sex"]])

print()


"""
===========================================================================
                    SELECT USING iloc[]
===========================================================================

iloc[]

Position-based indexing.

Syntax

df.iloc[row,column]
"""

print(df.iloc[0:5])

print()

print(df.iloc[0:5,0:4])

print()

print(df.iloc[:,0:3])

print()


"""
===========================================================================
                    BOOLEAN INDEXING
===========================================================================

Selecting rows based on conditions.
"""

print("="*70)
print("AGE > 30")
print("="*70)

print(df[df["Age"]>30])

print()


"""
===========================================================================
                    MULTIPLE CONDITIONS
===========================================================================

Use

&

|

~
"""

print("="*70)
print("MALE PASSENGERS")
print("="*70)

print(

df[

(df["Sex"]=="male")

]

)

print()


print("="*70)
print("FEMALE PASSENGERS AGE > 25")
print("="*70)

print(

df[

(df["Sex"]=="female") &

(df["Age"]>25)

]

)

print()


print("="*70)
print("FARE > 100")
print("="*70)

print(

df[df["Fare"]>100]

)

print()


"""
===========================================================================
                    isin()
===========================================================================

Checks whether values exist in a list.
"""

print(

df[

df["Embarked"].isin(

["C","S"]

)

]

)

print()


"""
===========================================================================
                    between()
===========================================================================

Checks values within a range.
"""

print(

df[

df["Age"].between(20,40)

]

)

print()


"""
===========================================================================
                    query()
===========================================================================

Alternative way to filter.
"""

print(

df.query(

"Age > 30"

)

)

print()


print(

df.query(

"Sex=='female'"

)

)

print()


"""
===========================================================================
                    SORT FILTERED DATA
===========================================================================
"""

filtered = df[

df["Age"]>40

]

print(

filtered.sort_values(

by="Fare",

ascending=False

)

)

print()


"""
===========================================================================
                    SELECT TOP PASSENGERS
===========================================================================
"""

print(

df.nlargest(

10,

"Fare"

)

)

print()


print(

df.nsmallest(

10,

"Age"

)

)

print()


"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Suppose

Company wants Female Employees
Age > 25
Salary > 50000

Boolean Indexing can easily filter them.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.Difference between loc[] and iloc[]?
2.Difference between Series and DataFrame?
3.How to filter Age > 30?
4.Difference between & and and?
5.What is Boolean Indexing?
6.What is isin()?
7.What is between()?
8.What is query()?
9.How to select multiple columns?
10.How to sort filtered data?

===========================================================================
"""