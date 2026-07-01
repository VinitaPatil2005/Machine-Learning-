"""
===========================================================================
                INTRODUCTION TO DATA PREPROCESSING
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("              DATA PREPROCESSING INTRODUCTION")
print("="*80)

print()

print(df.head())

print()


"""
===========================================================================
                    WHAT IS DATA PREPROCESSING?
===========================================================================

Data Preprocessing is the process of converting raw data
into clean and useful data before applying
Machine Learning algorithms.

Raw Data
↓
Clean Data
↓
Machine Learning Model
↓
Prediction

Without preprocessing,Machine Learning models produce poor results.

===========================================================================
                    WHY DO WE NEED DATA PREPROCESSING?
===========================================================================

Real-world datasets contain

- Missing Values
- Duplicate Records
- Categorical Data
- Different Scales
- Outliers
- Noise

Machine Learning algorithms cannot work efficiently
on raw data.

Therefore, Data Preprocessing is required.

===========================================================================
                    MACHINE LEARNING WORKFLOW
===========================================================================

Collect Data

↓

Read Dataset

↓

Data Inspection

↓

Data Cleaning

↓

Data Preprocessing

↓

Exploratory Data Analysis

↓

Feature Engineering

↓

Train Test Split

↓

Train Model

↓

Evaluate Model

↓

Prediction

===========================================================================
                    TYPES OF DATA PREPROCESSING
===========================================================================

1.Handling Missing Values
------------------------------------
2.Encoding Categorical Variables
------------------------------------
3.Feature Scaling
------------------------------------
4.Handling Outliers
------------------------------------
5.Train Test Split
------------------------------------
6.Imbalanced Data Handling
------------------------------------
7.Feature Selection
------------------------------------
8.Feature Engineering

===========================================================================
                    STEP 1 : DATA INSPECTION
===========================================================================

Before preprocessing, inspect the dataset.

Useful Functions

head()
info()
describe()
shape
isnull()
dtypes
"""

print("="*80)
print("DATASET INFORMATION")
print("="*80)

print()

print(df.info())

print()

print(df.describe())

print()

print("Shape :",df.shape)

print()

print("Missing Values")

print(df.isnull().sum())

print()


"""
===========================================================================
                    STEP 2 : IDENTIFY PROBLEMS
===========================================================================

Check

- Missing Values
- Wrong Data Types
- Duplicate Records
- Outliers
- Categorical Columns
- Numerical Columns
"""

print("="*80)
print("DATA TYPES")
print("="*80)

print(df.dtypes)

print()


"""
===========================================================================
                    STEP 3 : IDENTIFY NUMERICAL COLUMNS
===========================================================================
"""

print("="*80)
print("NUMERICAL COLUMNS")
print("="*80)

numerical = df.select_dtypes(include=["int64","float64"])

print(numerical.columns)

print()


"""
===========================================================================
                    STEP 4 : IDENTIFY CATEGORICAL COLUMNS
===========================================================================
"""

print("="*80)
print("CATEGORICAL COLUMNS")
print("="*80)

categorical = df.select_dtypes(include=["object"])

print(categorical.columns)

print()


"""
===========================================================================
                    COMMON PREPROCESSING OPERATIONS
===========================================================================

Missing Values
↓
Fill or Remove

------------------------------------
Categorical Data
↓
Encode

------------------------------------
Different Scales
↓
Scale Features

------------------------------------
Outliers
↓
Detect & Handle

------------------------------------
Split Dataset
↓
Train Test Split

===========================================================================
                    WHY PREPROCESSING IS IMPORTANT?
===========================================================================

Without preprocessing

- Wrong Predictions
- Poor Accuracy
- Slow Training
- Model Bias

With preprocessing

- Better Accuracy
- Better Performance
- Better Generalization
- Faster Training

===========================================================================
                    LIBRARIES USED
===========================================================================

Pandas
↓
Reading Dataset

------------------------------------
NumPy
↓
Numerical Operations

------------------------------------
Scikit-Learn
↓
Machine Learning
↓
Preprocessing
↓
Scaling
↓
Encoding
↓
Imputation

===========================================================================
                    COMMON PREPROCESSING TECHNIQUES
===========================================================================

Technique                           Purpose

----------------------------------------------------

Missing Values                       Fill Missing Data

----------------------------------------------------

Encoding                            Convert Text to Numbers

----------------------------------------------------

Scaling                              Bring Features to Same Scale

----------------------------------------------------

Outliers                             Remove Extreme Values

----------------------------------------------------

Train Test Split                      Separate Training and Testing Data

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.What is Data Preprocessing?
2.Why is preprocessing imporant?
3.What are the steps in preprocessing?
4.What problems exist in raw datasets?
5.What is Feature Scaling?
6.What is Encoding?
7.What are Missing Values?
8.Why perform Train-Test Split?
9.What are Outliers?
10.Why is preprocessing required before ML?

===========================================================================
"""