# Feature Engineering - Quick Revision Notes

---

# What is Feature Engineering?

Feature Engineering is the process of creating, transforming, selecting and extracting useful features from raw data to improve Machine Learning models.

Purpose

- Improve Accuracy
- Improve Model Performance
- Reduce Noise
- Better Representation
- Reduce Overfitting

---

# Workflow

```text
Raw Data
    ↓
Cleaning
    ↓
EDA
    ↓
Feature Creation
    ↓
Transformation
    ↓
Encoding
    ↓
Scaling
    ↓
Feature Selection
    ↓
Dimensionality Reduction
    ↓
Machine Learning
```

---

# Types of Feature Engineering

## Feature Creation

Create new columns

Examples

- Family Size
- Age Group
- Fare Per Person
- Loan to Income Ratio

---

## Feature Transformation

Transform existing values

Examples

- Log
- Square Root
- Standardization
- Normalization

---

## Feature Extraction

Extract useful information

Examples

- Year
- Month
- Domain Name
- Keywords

---

## Feature Selection

Keep only important features.

---

# Feature Transformation

## Standardization

```text
Mean = 0

Standard Deviation = 1
```

Used in

- Linear Regression
- Logistic Regression
- SVM
- PCA

---

## Normalization

```text
Range

0 → 1
```

Used in

- Neural Networks
- Deep Learning

---

# Log Transformation

Used for

- Right Skewed Data
- Salary
- House Prices
- Medical Expenses

---

# Power Transformations

- Log
- Log1p
- Square Root
- Cube Root
- Box-Cox
- Yeo-Johnson

---

# Binning

Methods

- Equal Width
- Equal Frequency
- Manual Binning

Functions

```python
pd.cut()

pd.qcut()
```

---

# Date Features

Extract

- Year
- Month
- Day
- Quarter
- Week
- Weekend
- Day Name

Function

```python
pd.to_datetime()
```

---

# Text Features

Pipeline

```text
Lowercase
    ↓
Remove Punctuation
    ↓
Tokenization
    ↓
Stopwords
    ↓
Stemming
    ↓
Lemmatization
    ↓
Bag of Words
    ↓
TF-IDF
```

---

# Feature Selection

Methods

## Filter

- Correlation
- Variance Threshold
- Chi-Square
- Mutual Information

---

## Wrapper

- Forward Selection
- Backward Elimination
- RFE

---

## Embedded

- Lasso
- Decision Tree
- Random Forest
- XGBoost

---

# Dimensionality Reduction

## PCA

- Feature Extraction
- Reduce Dimensions
- Explained Variance

---

## LDA

Supervised

---

## t-SNE

Visualization

---

# Important Libraries

```python
pandas

numpy

matplotlib

seaborn

scikit-learn

nltk
```

---

# Frequently Used Classes

```python
StandardScaler()

MinMaxScaler()

PowerTransformer()

LabelEncoder()

VarianceThreshold()

SelectKBest()

RFE()

PCA()

CountVectorizer()

TfidfVectorizer()
```

---

# Common Errors

- Ignoring missing values
- Creating unnecessary features
- Data leakage
- Scaling before train-test split
- Applying log on negative values
- Fitting transformers on test data
- Removing useful features

---

# Interview Questions

1. What is Feature Engineering?
2. Why is Feature Engineering important?
3. Difference between Feature Selection and Feature Extraction?
4. Difference between Standardization and Normalization?
5. What is Log Transformation?
6. What is Box-Cox Transformation?
7. What is PCA?
8. Difference between Filter and Wrapper methods?
9. Why is Feature Selection important?
10. What is data leakage?

---

# Revision Flow

```text
Feature Creation
        ↓
Transformation
        ↓
Encoding
        ↓
Scaling
        ↓
Selection
        ↓
PCA
        ↓
Machine Learning
```

---

# Remember

- Better features usually outperform more complex algorithms.
- Feature Engineering is one of the most important skills in Data Science.
- Always perform Feature Engineering after EDA.
- Avoid data leakage.
- Validate every engineered feature using model performance.