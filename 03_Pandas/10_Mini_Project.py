"""
===========================================================================
                    PANDAS MINI PROJECT

                    TITANIC DATA ANALYSIS

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================

Project Objectives

- Load Dataset
- Inspect Dataset
- Handle Missing Values
- Data Cleaning
- Feature Engineering
- Filtering
- Sorting
- GroupBy
- Statistics
- Save Clean Dataset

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
print("                TITANIC DATA ANALYSIS PROJECT")
print("="*80)

print()

# ==========================================================================
# First Five Rows
# ==========================================================================

print("First Five Rows\n")

print(df.head())

print()

# ==========================================================================
# Dataset Information
# ==========================================================================

print("="*80)
print("DATASET INFORMATION")
print("="*80)

print()

print("Shape :",df.shape)

print("Rows :",df.shape[0])

print("Columns :",df.shape[1])

print()

print(df.info())

print()

# ==========================================================================
# Missing Values
# ==========================================================================

print("="*80)
print("MISSING VALUES")
print("="*80)

print(df.isnull().sum())

print()

# ==========================================================================
# Fill Missing Values
# ==========================================================================

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["Cabin"] = df["Cabin"].fillna("Unknown")

print("Missing Values After Cleaning\n")

print(df.isnull().sum())

print()

# ==========================================================================
# Duplicate Records
# ==========================================================================

print("="*80)
print("DUPLICATE RECORDS")
print("="*80)

print("Duplicates :",df.duplicated().sum())

df = df.drop_duplicates()

print()

# ==========================================================================
# Basic Statistics
# ==========================================================================

print("="*80)
print("BASIC STATISTICS")
print("="*80)

print(df.describe())

print()

# ==========================================================================
# Survival Count
# ==========================================================================

print("="*80)
print("SURVIVAL COUNT")
print("="*80)

print(df["Survived"].value_counts())

print()

# ==========================================================================
# Male vs Female
# ==========================================================================

print("="*80)
print("PASSENGERS BY GENDER")
print("="*80)

print(df["Sex"].value_counts())

print()

# ==========================================================================
# Passenger Class
# ==========================================================================

print("="*80)
print("PASSENGERS BY CLASS")
print("="*80)

print(df["Pclass"].value_counts())

print()

# ==========================================================================
# Average Age
# ==========================================================================

print("="*80)
print("AVERAGE AGE")
print("="*80)

print(df["Age"].mean())

print()

# ==========================================================================
# Average Fare
# ==========================================================================

print("="*80)
print("AVERAGE FARE")
print("="*80)

print(df["Fare"].mean())

print()

# ==========================================================================
# Top 10 Highest Fare
# ==========================================================================

print("="*80)
print("TOP 10 HIGHEST FARE")
print("="*80)

print(

df.sort_values(

by="Fare",

ascending=False

).head(10)

)

print()

# ==========================================================================
# Age Group
# ==========================================================================

def age_group(age):

    if age<18:

        return "Child"

    elif age<60:

        return "Adult"

    else:

        return "Senior"

df["Age_Group"] = df["Age"].apply(age_group)

print(df[["Age","Age_Group"]].head())

print()

# ==========================================================================
# Fare Category
# ==========================================================================

df["Fare_Category"] = df["Fare"].apply(

lambda x:

"High"

if x>100

else "Low"

)

print(df[["Fare","Fare_Category"]].head())

print()

# ==========================================================================
# Survival by Gender
# ==========================================================================

print("="*80)
print("SURVIVAL BY GENDER")
print("="*80)

print(

df.groupby("Sex")["Survived"].mean()

)

print()

# ==========================================================================
# Average Fare by Class
# ==========================================================================

print("="*80)
print("AVERAGE FARE BY CLASS")
print("="*80)

print(

df.groupby("Pclass")["Fare"].mean()

)

print()

# ==========================================================================
# Average Age by Gender
# ==========================================================================

print("="*80)
print("AVERAGE AGE BY GENDER")
print("="*80)

print(

df.groupby("Sex")["Age"].mean()

)

print()

# ==========================================================================
# Multiple Aggregation
# ==========================================================================

print("="*80)
print("MULTIPLE AGGREGATION")
print("="*80)

print(

df.groupby("Pclass")["Fare"].agg(

["mean","min","max","sum","count"]

)

)

print()

# ==========================================================================
# Filtering
# ==========================================================================

print("="*80)
print("FEMALE PASSENGERS")
print("="*80)

print(

df[df["Sex"]=="female"].head()

)

print()

print("="*80)
print("PASSENGERS AGE > 50")
print("="*80)

print(

df[df["Age"]>50].head()

)

print()

print("="*80)
print("FIRST CLASS PASSENGERS")
print("="*80)

print(

df[df["Pclass"]==1].head()

)

print()

# ==========================================================================
# Save Clean Dataset
# ==========================================================================

df.to_csv(

"Clean_Titanic.csv",

index=False

)

print("="*80)
print("CLEAN DATASET SAVED")
print("="*80)

print()

# ==========================================================================
# Project Summary
# ==========================================================================

print("="*80)
print("PROJECT SUMMARY")
print("="*80)

print()

print("Total Passengers :",len(df))

print("Average Age :",round(df["Age"].mean(),2))

print("Average Fare :",round(df["Fare"].mean(),2))

print("Highest Fare :",df["Fare"].max())

print("Lowest Fare :",df["Fare"].min())

print("Male Passengers :",len(df[df["Sex"]=="male"]))

print("Female Passengers :",len(df[df["Sex"]=="female"]))

print()

print("Project Completed Successfully")

# ==========================================================================
# Interview Questions
# ==========================================================================

"""

1.Why did we fill missing Age using Median?

2.Why did we use Mode for Embarked?

3.Why did we use GroupBy?

4.Difference between count() and value_counts()?

5.How did we create new features?

6.Why is Feature Engineering important?

7.How did we remove duplicates?

8.Why save cleaned dataset?

9.Which ML algorithm can be applied?

10.What improvements can be made?

"""

# ==========================================================================
# Future Improvements
# ==========================================================================

"""

- Visualize using Matplotlib
- Visualize using Seaborn
- Perform EDA
- Feature Engineering
- Train Logistic Regression
- Train Decision Tree
- Predict Survival

"""

print("\nEnd of Project")