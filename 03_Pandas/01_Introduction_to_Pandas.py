"""
===========================================================================
                    INTRODUCTION TO PANDAS
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""
# ==========================================================================
# Import Pandas
# ==========================================================================

import pandas as pd

# Check Installed Version

print("Pandas Version :", pd.__version__)

print()


"""
===========================================================================
                            WHAT IS PANDAS?
===========================================================================

Pandas is an open-source Python library used for

- Data Cleaning
- Data Manipulation
- Data Analysis
- Data Transformation
- Preparing Data for Machine Learning

It is built on top of NumPy.

The name Pandas comes from

"Panel Data."

===========================================================================

Real World Example

Suppose a company has 10000 Employee Records
Instead of storing data inside Python Lists, we store it inside a Pandas DataFrame.

This makes searching, filtering and analyzing data much easier.

===========================================================================
                        WHY DO WE USE PANDAS?
===========================================================================

Python Lists

- Slow
- Difficult to filter
- Difficult to analyze
- No table structure

---------------------------------------------------------

NumPy

- Very Fast
- Excellent for Mathematical Operations
- Difficult for handling tabular datasets

---------------------------------------------------------

Pandas

- Reads CSV Files
- Reads Excel Files
- Handles Missing Values
- Filters Data
- Sorts Data
- Groups Data
- Creates Reports
- Used in Machine Learning

===========================================================================
                        APPLICATIONS OF PANDAS
===========================================================================

- Data Science
- Machine Learning
- Artificial Intelligence
- Data Analytics
- Business Intelligence
- Financial Analysis
- Medical Data Analysis
- Stock Market Analysis
- Customer Analytics
- Sales Analysis
- Exploratory Data Analysis (EDA)

===========================================================================
                        MAIN DATA STRUCTURES
===========================================================================

Pandas has only TWO major data structures.

1.Series

    ↓

One-Dimensional

---------------------------------------------------------

2.DataFrame

     ↓

Two-Dimensional

Similar to an Excel Sheet.
"""



# ==========================================================================
# Series Example
# ==========================================================================

print("="*70)

print("SERIES EXAMPLE")

print("="*70)

marks = pd.Series([85,90,78,92,88])

print(marks)

print()

print(type(marks))

print()



# ==========================================================================
# DataFrame Example
# ==========================================================================

print("="*70)

print("DATAFRAME EXAMPLE")

print("="*70)

students = {

    "Roll No":[101,102,103,104],

    "Name":["Amit","Neha","Rahul","Sneha"],

    "Marks":[85,90,78,92]

}

df = pd.DataFrame(students)

print(df)

print()

print(type(df))

print()



"""
===========================================================================
                    SERIES VS DATAFRAME
===========================================================================

Series

- One Column
- One Dimension
- Similar to NumPy Array

---------------------------------------------------------

DataFrame

- Multiple Columns
- Two Dimensions
- Similar to Excel Table


===========================================================================
                    WHY IS PANDAS IMPORTANT IN ML?
===========================================================================

Machine Learning works on datasets.

Datasets are mostly available as

- CSV
- Excel
- SQL
- JSON

Pandas helps to

Read

↓

Clean

↓

Analyze

↓

Prepare

↓

Train Machine Learning Model

Without Pandas, real-world ML becomes very difficult.

===========================================================================
                    PANDAS WORKFLOW
===========================================================================

CSV File

↓

Read Dataset

↓

Inspect Dataset

↓

Handle Missing Values

↓

Remove Duplicates

↓

Feature Engineering

↓

EDA

↓

Machine Learning Model

↓

Prediction

===========================================================================
                    PANDAS VS NUMPY
===========================================================================

                NumPy                Pandas

---------------------------------------------------------

Data Type

Array

Table

---------------------------------------------------------

Dimensions

1D,2D,3D

Series & DataFrame

---------------------------------------------------------

Purpose

Numerical Computation

Data Analysis

---------------------------------------------------------

Missing Values

Limited

Excellent Support

---------------------------------------------------------

CSV Support

No

Yes

---------------------------------------------------------

Excel Support

No

Yes

---------------------------------------------------------

Machine Learning

Supports

Most Common Library

===========================================================================
                    ADVANTAGES OF PANDAS
===========================================================================

- Easy Data Cleaning
- Missing Value Handling
- Data Filtering
- Data Grouping
- Fast Analysis
- CSV Support
- Excel Support
- SQL Support
- Time Series Support
- Visualization Support

===========================================================================
                    REAL WORLD DATASET EXAMPLES
===========================================================================

Using Pandas we can analyze

- Titanic Dataset
- Netflix Dataset
- Employee Dataset
- IPL Dataset
- Sales Dataset
- Student Dataset
- Hospital Dataset
- Banking Dataset
- Customer Churn Dataset

These datasets are commonly used in Machine Learning Projects.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.What is Pandas?
2.Why do we use Pandas?
3.Difference between Pandas and NumPy?
4.What is Series?
5.What is DataFrame?
6.Why is Pandas built on NumPy?
7.Applications of Pandas?
8.Why is Pandas important in Machine Learning?
9.Which data structure is mostly used in ML?
10.Can Pandas read CSV files?

===========================================================================
"""