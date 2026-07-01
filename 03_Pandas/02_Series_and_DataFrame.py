"""
===========================================================================
                    SERIES AND DATAFRAME
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

"""

# ==========================================================================
# Import Pandas
# ==========================================================================

import pandas as pd

"""
===========================================================================
                            SERIES
===========================================================================

Series is a One-Dimensional labeled array.

It stores
- Data
- Index

Syntax

pd.Series(data)
"""

print("="*70)
print("SERIES")
print("="*70)

marks = pd.Series([85,90,78,92,88])

print(marks)

print()


"""
===========================================================================
                Creating Series using Custom Index
===========================================================================
"""

students = pd.Series(

    [85,90,78,92],

    index=["Amit","Neha","Rahul","Sneha"]

)

print(students)

print()


"""
===========================================================================
                Creating Series using Dictionary
===========================================================================
"""

marks = {

    "Math":85,

    "Science":90,

    "English":88

}

series = pd.Series(marks)

print(series)

print()


"""
===========================================================================
                Accessing Series Elements
===========================================================================
"""

print("First Element")

print(series[0])

print()

print("Math Marks")

print(series["Math"])

print()


"""
===========================================================================
                Series Attributes
===========================================================================
"""

print("Shape")

print(series.shape)

print()

print("Size")

print(series.size)

print()

print("Data Type")

print(series.dtype)

print()

print("Index")

print(series.index)

print()

print("Values")

print(series.values)

print()


"""
===========================================================================
                Mathematical Operations
===========================================================================
"""

numbers = pd.Series([10,20,30,40])

print("Numbers")
print(numbers)

print()

print("Add 10")
print(numbers+10)

print()

print("Multiply by 2")
print(numbers*2)

print()

print("Square")
print(numbers**2)

print()


"""
===========================================================================
                        DATAFRAME
===========================================================================

DataFrame

Two-Dimensional

Rows * Columns

Similar to Excel Table
"""

print("="*70)
print("DATAFRAME")
print("="*70)

student_data = {

    "Roll No":[101,102,103,104],

    "Name":["Amit","Neha","Rahul","Sneha"],

    "Age":[20,21,20,22],

    "Marks":[85,90,78,92]

}

df = pd.DataFrame(student_data)

print(df)

print()


"""
===========================================================================
                DataFrame Attributes
===========================================================================
"""

print("Shape")

print(df.shape)

print()

print("Size")

print(df.size)

print()

print("Rows")

print(len(df))

print()

print("Columns")

print(df.columns)

print()

print("Data Types")

print(df.dtypes)

print()

print("Index")

print(df.index)

print()

print("Values")

print(df.values)

print()


"""
===========================================================================
                Accessing Columns
===========================================================================
"""

print(df["Name"])

print()

print(df["Marks"])

print()


"""
===========================================================================
                Accessing Multiple Columns
===========================================================================
"""

print(

df[

["Name","Marks"]

]

)

print()


"""
===========================================================================
                Adding New Column
===========================================================================
"""

df["Result"]=["Pass","Pass","Pass","Pass"]

print("Updated DataFrame")
print(df)

print()


"""
===========================================================================
                Updating Column
===========================================================================
"""

df["Marks"]=df["Marks"]+5

print("Updated DataFrame")
print(df)

print()


"""
===========================================================================
                Deleting Column
===========================================================================
"""

df.drop(

"Result",

axis=1,

inplace=True

)

print(df)

print()


"""
===========================================================================
                Renaming Columns
===========================================================================
"""

df.rename(

columns={

"Marks":"Score"

},

inplace=True

)

print(df)

print()


"""
===========================================================================
                Creating DataFrame from List
===========================================================================
"""

data = [

[101,"Amit",85],

[102,"Neha",90],

[103,"Rahul",78]

]

df2 = pd.DataFrame(

data,

columns=["Roll","Name","Marks"]

)

print(df2)

print()


"""
===========================================================================
                Creating DataFrame using NumPy
===========================================================================
"""

import numpy as np

array = np.random.randint(

1,

100,

(5,3)

)

df3 = pd.DataFrame(

array,

columns=["Math","Science","English"]

)

print(df3)

print()


"""
===========================================================================
                Real World Example
===========================================================================

Suppose

Hospital Dataset

Patient ID

Name

Age

Disease

Bill Amount
"""

hospital = {

"ID":[1,2,3],

"Name":["Raj","Anita","Vikas"],

"Age":[35,42,29],

"Disease":["Flu","Diabetes","Asthma"]

}

hospital_df = pd.DataFrame(hospital)

print(hospital_df)

print()

"""
===========================================================================
                Interview Questions
===========================================================================

1.What is Series?
2.What is DataFrame?
3.Difference between Series and DataFrame?
4.How do you create DataFrame?
5.How do you add a column?
6.How do you delete a column?
7.Difference between shape and size?
8.How do you rename columns?
9.What does values return?
10.Can DataFrame store different data types?
===========================================================================
"""