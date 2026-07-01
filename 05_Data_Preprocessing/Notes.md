# Data Preprocessing - Quick Revision Notes

---

# What is Data Preprocessing?

Data Preprocessing is the process of converting raw data into clean and meaningful data before training a Machine Learning model.

---

# Why Data Preprocessing?

- Improves model accuracy
- Handles missing values
- Removes inconsistencies
- Converts categorical data into numerical form
- Makes features comparable
- Reduces model bias

---

# Data Preprocessing Workflow

```text
Raw Data
    ↓
Data Cleaning
    ↓
Missing Values
    ↓
Encoding
    ↓
Feature Scaling
    ↓
Outlier Handling
    ↓
Train-Test Split
    ↓
Pipeline
    ↓
Machine Learning Model
```

---

# Missing Values

### Check Missing Values

```python
df.isnull().sum()
```

### Handle Missing Values

```python
SimpleImputer()
```

Methods

- Mean
- Median
- Most Frequent
- Constant

---

# Encoding

### Label Encoding

```python
LabelEncoder()
```

Used for

- Binary Categories

---

### One Hot Encoding

```python
OneHotEncoder()

pd.get_dummies()
```

Used for

- Nominal Data

---

### Ordinal Encoding

```python
OrdinalEncoder()
```

Used for

- Ordered Categories

---

# Feature Scaling

### StandardScaler

```python
StandardScaler()
```

Mean = 0

Standard Deviation = 1

---

### MinMaxScaler

```python
MinMaxScaler()
```

Range

0 → 1

---

### RobustScaler

```python
RobustScaler()
```

Uses

- Median
- IQR

---

### MaxAbsScaler

```python
MaxAbsScaler()
```

Suitable for sparse data.

---

### Normalizer

```python
Normalizer()
```

Normalizes each row independently.

---

# Outliers

Detection Methods

- IQR
- Z-Score

Solutions

- Remove
- Cap
- Transform

---

# Train-Test Split

```python
train_test_split()
```

Common Ratios

- 80 : 20
- 75 : 25
- 70 : 30

Important Parameters

- test_size
- random_state
- stratify
- shuffle

---

# Imbalanced Data

Solutions

- Random Oversampling
- Random Undersampling
- SMOTE
- Class Weight

---

# Pipeline

Pipeline automates preprocessing steps.

Components

- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer

---

# Common Errors

- Training on raw data
- Ignoring missing values
- Scaling before Train-Test Split
- Fitting preprocessing on test data
- Using Label Encoding for nominal data
- Ignoring outliers

---

# Important Scikit-Learn Classes

```python
SimpleImputer

LabelEncoder

OneHotEncoder

OrdinalEncoder

StandardScaler

MinMaxScaler

RobustScaler

MaxAbsScaler

Normalizer

Pipeline

ColumnTransformer

train_test_split

SMOTE
```

---

# Interview Questions

- What is Data Preprocessing?
- Why is preprocessing important?
- What is data leakage?
- Difference between Mean and Median Imputation?
- Difference between Label Encoding and One Hot Encoding?
- Difference between StandardScaler and MinMaxScaler?
- What is SMOTE?
- Why is Train-Test Split necessary?
- What is Pipeline?
- What is ColumnTransformer?

---

# Revision Flow

```text
Dataset
    ↓
Missing Values
    ↓
Encoding
    ↓
Scaling
    ↓
Outliers
    ↓
Train-Test Split
    ↓
Pipeline
    ↓
Machine Learning Model
```

---

# Remember

- Always split data before fitting preprocessing objects.
- Never preprocess the test data independently.
- Always use the same fitted preprocessing objects for both training and testing.
- Pipelines make preprocessing reproducible and prevent data leakage.