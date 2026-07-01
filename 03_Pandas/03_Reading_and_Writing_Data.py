"""
===========================================================================
                READING AND WRITING DATA USING PANDAS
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
                        WHY READ DATA?
===========================================================================

In Data Science, data is usually stored in

- CSV
- Excel
- JSON
- SQL Database
- APIs

Before analyzing data, we first load it into Pandas.

===========================================================================
                        READ CSV FILE
===========================================================================

Syntax

pd.read_csv("filename.csv")
"""

# Example

df = pd.read_csv("students.csv")

print(df)
print()


"""
===========================================================================
                    READ FIRST FIVE ROWS
===========================================================================
"""

print(df.head())
print()


"""
===========================================================================
                    READ LAST FIVE ROWS
===========================================================================
"""

print(df.tail())
print()


"""
===========================================================================
                    READ SPECIFIC NUMBER OF ROWS
===========================================================================
"""

print(df.head(10))
print()

print(df.tail(3))
print()


"""
===========================================================================
                    READ SELECTED COLUMNS
===========================================================================

usecols
Loads only required columns.
Saves memory.
"""

students = pd.read_csv(

"students.csv",

usecols=["Name","Marks"]

)

print(students)
print()

"""
===========================================================================
                    SKIP ROWS
===========================================================================

skiprows
"""

students = pd.read_csv(

"students.csv",

skiprows=2

)

print(students)

print()


"""
===========================================================================
                    LIMIT NUMBER OF ROWS
===========================================================================

nrows

Useful for very large datasets.
"""

students = pd.read_csv(

"students.csv",

nrows=5

)

print(students)

print()


"""
===========================================================================
                    CHANGE COLUMN NAMES
===========================================================================

names
"""

students = pd.read_csv(

"students.csv",

names=["Roll","Student","Score"]

)

print(students)

print()


"""
===========================================================================
                    INDEX COLUMN
===========================================================================

index_col
"""

students = pd.read_csv(

"students.csv",

index_col="Roll No"

)

print(students)

print()


"""
===========================================================================
                    READ EXCEL FILE
===========================================================================

Syntax

pd.read_excel()
"""

employees = pd.read_excel(

"employees.xlsx"

)

print(employees)

print()


"""
===========================================================================
                    READ JSON FILE
===========================================================================

Syntax

pd.read_json()
"""

data = pd.read_json(

"students.json"

)

print(data)

print()


"""
===========================================================================
                    WRITE CSV FILE
===========================================================================

Syntax

to_csv()
"""

df.to_csv(

"output.csv",

index=False

)

print("CSV Saved Successfully.")

print()


"""
===========================================================================
                    WRITE EXCEL FILE
===========================================================================

Syntax

to_excel()
"""

df.to_excel(

"output.xlsx",

index=False

)

print("Excel Saved Successfully.")

print()


"""
===========================================================================
                    WRITE JSON FILE
===========================================================================

Syntax

to_json()
"""

df.to_json(

"output.json"

)

print("JSON Saved Successfully.")

print()


"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Suppose

Titanic Dataset

↓

Read CSV

↓

Analyze

↓

Clean

↓

Train ML Model
"""

titanic = pd.read_csv(

"titanic.csv"

)

print(titanic.head())

print()


"""
===========================================================================
                    COMMON PARAMETERS
===========================================================================

filepath
↓
File Name
--------------------------------

usecols
↓
Selected Columns
--------------------------------

skiprows
↓
Ignore Rows
--------------------------------

nrows
↓
Read Limited Rows
--------------------------------

index_col
↓
Set Index
--------------------------------

header
↓
Header Row
--------------------------------

names
↓
Custom Column Names

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.Difference between read_csv() and read_excel()?
2.What is usecols?
3.What is index_col?
4.What is skiprows?
5.What is nrows?
6.How do you save DataFrame?
7.How to remove index while saving?
8.How do you rename columns while reading?
9.Which function reads JSON?
10.Most commonly used Pandas function?

===========================================================================
"""