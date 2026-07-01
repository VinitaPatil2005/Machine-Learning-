"""
===========================================================================
                    PREPROCESSING PIPELINE
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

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
print("                  PREPROCESSING PIPELINE")
print("=" * 80)

print()

print(df.head())

print()

"""
===========================================================================
                        WHAT IS A PIPELINE?
===========================================================================

A Pipeline is a sequence of preprocessing steps
performed automatically in the correct order.

Instead of writing preprocessing code multiple times,

Pipeline performs

- Missing Value Handling
- Encoding
- Feature Scaling

automatically.
It reduces coding errors
and improves code readability.
"""

"""
===========================================================================
                    WHY USE A PIPELINE?
===========================================================================

Advantages

- Clean Code
- Reusable
- Prevents Data Leakage
- Easy Model Deployment
- Industry Standard
"""

"""
===========================================================================
                    SELECT FEATURES
===========================================================================
"""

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

"""
===========================================================================
                    TRAIN TEST SPLIT
===========================================================================
"""

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("Training Shape")

print(X_train.shape)

print()

print("Testing Shape")

print(X_test.shape)

print()

"""
===========================================================================
                    NUMERICAL COLUMNS
===========================================================================
"""

numerical_features = [

    "Age",

    "Fare"

]

"""
===========================================================================
                    CATEGORICAL COLUMNS
===========================================================================
"""

categorical_features = [

    "Sex",

    "Embarked"

]

"""
===========================================================================
                    NUMERICAL PIPELINE
===========================================================================

Steps

1. Fill Missing Values
2. Scale Features
"""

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

"""
===========================================================================
                    CATEGORICAL PIPELINE
===========================================================================

Steps

1. Fill Missing Values
2. One Hot Encoding
"""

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

"""
===========================================================================
                    COLUMN TRANSFORMER
===========================================================================

Applies different preprocessing
to different columns.
"""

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

"""
===========================================================================
                    FIT AND TRANSFORM
===========================================================================
"""

X_train_processed = preprocessor.fit_transform(

    X_train

)

X_test_processed = preprocessor.transform(

    X_test

)

print("Processed Training Shape")

print(X_train_processed.shape)

print()

print("Processed Testing Shape")

print(X_test_processed.shape)

print()

"""
===========================================================================
                    FEATURE NAMES
===========================================================================
"""

feature_names = preprocessor.get_feature_names_out()

print("Processed Features")

print(feature_names)

print()

"""
===========================================================================
                    COMPLETE PREPROCESSING FLOW
===========================================================================

Titanic Dataset

↓

Train-Test Split

↓

Missing Value Handling

↓

Encoding

↓

Scaling

↓

Processed Dataset

↓

Machine Learning Model

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Customer Dataset

Age

Income

Gender

City

↓

Numerical Pipeline

- Fill Median
- StandardScaler

↓

Categorical Pipeline

- Fill Most Frequent
- One Hot Encoding

↓

ColumnTransformer

↓

Ready for Machine Learning

===========================================================================
                    BEST PRACTICES
===========================================================================

- Create separate pipelines for numerical
  and categorical features.
- Fit the pipeline only on the Training Data.
- Transform the Test Data using the same pipeline.
- Save the fitted pipeline for deployment.
- Use Pipeline for every production project.
===========================================================================
                            ERRORS
===========================================================================

1. Do not preprocess the entire dataset before Train-Test Split.
2. Never fit the pipeline on the Test Data.
3. Do not manually repeat preprocessing code.
4. Do not forget handle_unknown="ignore"
   while using OneHotEncoder.
5. Always preprocess numerical and categorical
   features separately.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is a Pipeline?
2. Why is Pipeline important?
3. What is ColumnTransformer?
4. Why create separate pipelines?
5. What is the advantage of Pipeline?
6. Why is fit() used only on Training Data?
7. Difference between fit_transform() and transform()?
8. What is remainder="passthrough"?
9. Why use handle_unknown="ignore"?
10. Why are Pipelines used in production?

===========================================================================
"""