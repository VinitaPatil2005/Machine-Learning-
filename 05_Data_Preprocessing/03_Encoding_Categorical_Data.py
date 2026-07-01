"""
===========================================================================
                ENCODING CATEGORICAL DATA
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Libraries
# ==========================================================================

import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder

# ==========================================================================
# Read Dataset
# ==========================================================================

df = pd.read_csv("../datasets/titanic.csv")

print("="*80)
print("               ENCODING CATEGORICAL DATA")
print("="*80)

print()

print(df.head())

print()

"""
===========================================================================
                    WHAT IS ENCODING?
===========================================================================

Machine Learning algorithms work with numbers.

They cannot understand text values directly.

Example

Sex

Male

Female

↓

0

1

This process is called Encoding.
"""

"""
===========================================================================
                    WHY DO WE NEED ENCODING?
===========================================================================

Categorical Data
↓
Machine Learning Model

*

Machine Learning works only with numerical values.
Therefore, convert categorical data into numbers.
"""

"""
===========================================================================
                    TYPES OF ENCODING
===========================================================================

- Label Encoding

- One Hot Encoding

- Ordinal Encoding

Choice depends on the type of data.
"""

"""
===========================================================================
                    LABEL ENCODING
===========================================================================

Used for

- Binary Categories

Example

Male

Female

↓

0

1
"""

label_encoder = LabelEncoder()

df["Sex_Label"] = label_encoder.fit_transform(df["Sex"])

print(df[["Sex","Sex_Label"]].head())

print()

print("Classes")

print(label_encoder.classes_)

print()

"""
===========================================================================
                    ORDINAL ENCODING
===========================================================================

Used when categories have an order.

Example

Education

School

Graduate

Post Graduate
"""

education = pd.DataFrame({

    "Education":[

        "School",

        "Graduate",

        "Post Graduate",

        "Graduate",

        "School"

    ]

})

ordinal = OrdinalEncoder(

categories=[

["School","Graduate","Post Graduate"]

]

)

education["Encoded"] = ordinal.fit_transform(

education[["Education"]]

)

print(education)

print()

"""
===========================================================================
                    ONE HOT ENCODING
===========================================================================

Creates a separate column for every category.

Suitable for
- Nominal Data

Example

Red

Blue

Green

↓

Red Blue Green

1    0     0

0    1     0

0    0     1
"""

encoder = OneHotEncoder(

sparse_output=False,

handle_unknown="ignore"

)

embarked = encoder.fit_transform(

df[["Embarked"]]

)

encoded_df = pd.DataFrame(

embarked,

columns=encoder.get_feature_names_out(["Embarked"])

)

print(encoded_df.head())

print()

"""
===========================================================================
                    PANDAS get_dummies()
===========================================================================

Simpler alternative to One Hot Encoding.
"""

dummy = pd.get_dummies(

df,

columns=["Embarked"],

dtype=int

)

print(dummy.head())

print()

"""
===========================================================================
                    ENCODING MULTIPLE COLUMNS
===========================================================================
"""

encoded = pd.get_dummies(

df,

columns=["Sex","Embarked"],

dtype=int

)

print(encoded.head())

print()

"""
===========================================================================
                    LABEL ENCODER EXAMPLE
===========================================================================
"""

cities = pd.DataFrame({

    "City":[

        "Pune",

        "Mumbai",

        "Delhi",

        "Pune",

        "Delhi"

    ]

})

encoder = LabelEncoder()

cities["City_Code"] = encoder.fit_transform(

cities["City"]

)

print(cities)

print()

"""
===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Customer Dataset

Gender

Male

Female

↓

Label Encoding

------------------------------------------------

City

Pune

Mumbai

Delhi

↓

One Hot Encoding

------------------------------------------------

Education

School

Graduate

Post Graduate

↓

Ordinal Encoding

------------------------------------------------

Encoded Dataset

↓

Machine Learning Model
"""

"""
===========================================================================
                    WHICH ENCODING SHOULD YOU USE?
===========================================================================

Label Encoding

- Binary Categories

- Target Labels

------------------------------------------------

One Hot Encoding

- Nominal Categories

- No Order Exists

------------------------------------------------

Ordinal Encoding

- Ordered Categories
"""

"""
===========================================================================
                            ERRORS
===========================================================================

1. Do not use Label Encoding for nominal data with many categories.
2. Do not use One Hot Encoding for ordered categories.
3. Always fit the encoder on training data only.
4. High-cardinality categorical columns can create too many dummy columns.
5. Missing values should be handled before encoding.

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1. What is Encoding?
2. Why is Encoding required?
3. Difference between Label Encoding and One Hot Encoding?
4. What is Ordinal Encoding?
5. What is Nominal Data?
6. What is Ordinal Data?
7. Why is One Hot Encoding preferred for nominal data?
8. What is get_dummies()?
9. Difference between LabelEncoder and OrdinalEncoder?
10. Which encoding technique is used for the Titanic dataset?

===========================================================================
"""