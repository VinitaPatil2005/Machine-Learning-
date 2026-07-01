"""
===========================================================================
                            DATA CLEANING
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
                    WHY DATA CLEANING?
===========================================================================

Real-world datasets are rarely clean.

Common Problems
- Missing Values
- Duplicate Rows
- Incorrect Data Types
- Wrong Column Names
- Extra Spaces
- Different Letter Cases

Before Machine Learning, datasets should be cleaned.

===========================================================================
                    duplicated()
===========================================================================

Checks duplicate rows.

Returns
True where rows are duplicates.
False where rows are unique.
"""

print("="*70)
print("DUPLICATE ROWS")
print("="*70)

print(df.duplicated())

print()

"""
===========================================================================
                    COUNT DUPLICATES
===========================================================================
"""

print("Total Duplicate Rows")

print(df.duplicated().sum())

print()


"""
===========================================================================
                    drop_duplicates()
===========================================================================

Removes duplicate rows.
"""

clean_df = df.drop_duplicates()

print(clean_df)

print()


"""
===========================================================================
                    rename()
===========================================================================

Rename column names.
"""

print("="*70)
print("RENAME COLUMN")
print("="*70)

new_df = df.rename(

columns={

"PassengerId":"Passenger_ID",

"Pclass":"Passenger_Class"

}

)

print(new_df.head())

print()


"""
===========================================================================
                    astype()
===========================================================================

Change Data Type.
"""

print(df["Pclass"].dtype)

print()

df["Pclass"] = df["Pclass"].astype(str)

print(df["Pclass"].dtype)

print()


"""
===========================================================================
                    replace()
===========================================================================

Replace old values with new values.
"""

print(df["Sex"].head())

print()

df["Sex"] = df["Sex"].replace(

{

"male":"Male",

"female":"Female"

}

)

print(df["Sex"].head())

print()


"""
===========================================================================
                    strip()
===========================================================================

Removes extra spaces.

Example

" Amit "

↓

"Amit"
"""

names = pd.Series([

" Amit ",

" Neha ",

" Rahul "

])

print(names)

print()

print(names.str.strip())

print()


"""
===========================================================================
                    lower()
===========================================================================

Converts text to lowercase.
"""

cities = pd.Series([

"PUNE",

"MUMBAI",

"DELHI"

])

print(cities.str.lower())

print()


"""
===========================================================================
                    upper()
===========================================================================

Converts text to uppercase.
"""

cities = pd.Series([

"pune",

"mumbai",

"delhi"

])

print(cities.str.upper())

print()


"""
===========================================================================
                    title()
===========================================================================

Converts text into Title Case.
"""

names = pd.Series([

"vinita patil",

"rahul sharma",

"neha joshi"

])

print(names.str.title())

print()


"""
===========================================================================
                    REMOVE EXTRA SPACES
===========================================================================
"""

df["Name"] = df["Name"].str.strip()

print(df["Name"].head())

print()


"""
===========================================================================
                    REPLACE MULTIPLE VALUES
===========================================================================
"""

status = pd.Series([

"P",

"F",

"P",

"P",

"F"

])

status = status.replace(

{

"P":"Pass",

"F":"Fail"

}

)

print(status)

print()


"""
===========================================================================
                    CHECK DATA TYPES
===========================================================================
"""

print(df.dtypes)

print()


"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Suppose

Employee Dataset
Problems
Employee Name
↓
Extra Spaces
Gender
↓
M
Male
male
Age
↓
Stored as String
Duplicate Employees
↓
Repeated Records
Cleaning Process
↓
Remove Duplicates
↓
Rename Columns
↓
Convert Data Types
↓
Remove Spaces
↓
Replace Incorrect Values
↓
Ready for Machine Learning

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.Difference between duplicated() and drop_duplicates()?
2.How do you rename columns?
3.How do you change datatype?
4.Difference between replace() and fillna()?
5.What does strip() do?
6.Difference between lower() and title()?
7.Why clean data before ML?
8.How do you remove duplicate rows?
9.How do you check data types?
10.What are common data cleaning steps?

===========================================================================
"""