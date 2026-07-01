"""
===========================================================================
                    DATA PREPROCESSING MINI PROJECT
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

Project

Titanic Dataset Preprocessing Pipeline

===========================================================================

Project Steps

- Read Dataset
- Inspect Dataset
- Identify Missing Values
- Separate Features and Target
- Train-Test Split
- Create Preprocessing Pipeline
- Transform Dataset
- Save Processed Dataset

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from sklearn.preprocessing import OneHotEncoder

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("=" * 80)
print("          TITANIC DATA PREPROCESSING PROJECT")
print("=" * 80)

print()

# ==========================================================================
# Display Dataset
# ==========================================================================

print("First Five Rows")

print(df.head())

print()

# ==========================================================================
# Dataset Information
# ==========================================================================

print("=" * 80)
print("DATASET INFORMATION")
print("=" * 80)

print()

print(df.info())

print()

print("Shape :", df.shape)

print()

print("Columns")

print(df.columns)

print()

print("Data Types")

print(df.dtypes)

print()

# ==========================================================================
# Missing Values
# ==========================================================================

print("=" * 80)
print("MISSING VALUES")
print("=" * 80)

print(df.isnull().sum())

print()

# ==========================================================================
# Duplicate Records
# ==========================================================================

print("=" * 80)
print("DUPLICATE RECORDS")
print("=" * 80)

print(df.duplicated().sum())

print()

# ==========================================================================
# Features and Target
# ==========================================================================

X = df[

    [

        "Pclass",

        "Sex",

        "Age",

        "Fare",

        "Embarked"

    ]

]

y = df["Survived"]

print("Features")

print(X.head())

print()

print("Target")

print(y.head())

print()

# ==========================================================================
# Train Test Split
# ==========================================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("=" * 80)
print("TRAIN TEST SPLIT")
print("=" * 80)

print()

print("Training Samples :", X_train.shape)

print()

print("Testing Samples :", X_test.shape)

print()

# ==========================================================================
# Numerical Features
# ==========================================================================

numerical_features = [

    "Age",

    "Fare"

]

# ==========================================================================
# Categorical Features
# ==========================================================================

categorical_features = [

    "Sex",

    "Embarked"

]

# ==========================================================================
# Numerical Pipeline
# ==========================================================================

numerical_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(strategy="median")

        ),

        (

            "scaler",

            StandardScaler()

        )

    ]

)

# ==========================================================================
# Categorical Pipeline
# ==========================================================================

categorical_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(

                strategy="most_frequent"

            )

        ),

        (

            "encoder",

            OneHotEncoder(

                handle_unknown="ignore"

            )

        )

    ]

)

# ==========================================================================
# Column Transformer
# ==========================================================================

preprocessor = ColumnTransformer(

    transformers=[

        (

            "num",

            numerical_pipeline,

            numerical_features

        ),

        (

            "cat",

            categorical_pipeline,

            categorical_features

        )

    ],

    remainder="passthrough"

)

# ==========================================================================
# Fit Pipeline
# ==========================================================================

X_train_processed = preprocessor.fit_transform(

    X_train

)

X_test_processed = preprocessor.transform(

    X_test

)

print("=" * 80)
print("PIPELINE COMPLETED")
print("=" * 80)

print()

print("Processed Training Shape")

print(X_train_processed.shape)

print()

print("Processed Testing Shape")

print(X_test_processed.shape)

print()

# ==========================================================================
# Feature Names
# ==========================================================================

feature_names = preprocessor.get_feature_names_out()

print("Feature Names")

print(feature_names)

print()

# ==========================================================================
# Convert to DataFrame
# ==========================================================================

X_train_processed = pd.DataFrame(

    X_train_processed,

    columns=feature_names

)

X_test_processed = pd.DataFrame(

    X_test_processed,

    columns=feature_names

)

print("=" * 80)
print("PROCESSED TRAINING DATA")
print("=" * 80)

print()

print(X_train_processed.head())

print()

# ==========================================================================
# Save Processed Dataset
# ==========================================================================

X_train_processed.to_csv(

    "Titanic_Train_Processed.csv",

    index=False

)

X_test_processed.to_csv(

    "Titanic_Test_Processed.csv",

    index=False

)

print("=" * 80)
print("FILES SAVED SUCCESSFULLY")
print("=" * 80)

print()

print("Saved Files")

print("- Titanic_Train_Processed.csv")

print("- Titanic_Test_Processed.csv")

print()

# ==========================================================================
# Project Summary
# ==========================================================================

print("=" * 80)
print("PROJECT SUMMARY")
print("=" * 80)

print()

print("Original Dataset Shape :", df.shape)

print()

print("Training Samples :", len(X_train))

print()

print("Testing Samples :", len(X_test))

print()

print("Number of Features :", len(feature_names))

print()

print("Project Completed Successfully")

print()

"""
===========================================================================
                    REAL WORLD WORKFLOW
===========================================================================

Raw Dataset

↓

Inspect Data

↓

Handle Missing Values

↓

Encode Categories

↓

Scale Features

↓

Train-Test Split

↓

Pipeline

↓

Processed Dataset

↓

Machine Learning Model

===========================================================================
                            ERRORS
===========================================================================

1. Never fit preprocessing steps on the complete dataset.
2. Always preprocess the Training Data first.
3. Always transform the Test Data using the fitted pipeline.
4. Never manually preprocess Training and Testing data separately.
5. Save the fitted pipeline in production applications.

===========================================================================
                        MEMORY TIPS
===========================================================================

Dataset

↓

Train-Test Split

↓

Pipeline

↓

Transform

↓

Train Model

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. Why do we use a preprocessing pipeline?
2. What are the advantages of Pipeline?
3. Why is ColumnTransformer required?
4. Why should preprocessing be performed after Train-Test Split?
5. What is data leakage?
6. Difference between fit(), transform() and fit_transform()?
7. Why use OneHotEncoder instead of LabelEncoder?
8. Why is StandardScaler applied only to numerical columns?
9. Why save the processed dataset?
10. How would you use this pipeline during deployment?

===========================================================================

Data Preprocessing Module Completed Successfully

===========================================================================

"""