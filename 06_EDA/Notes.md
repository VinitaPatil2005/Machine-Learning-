# Exploratory Data Analysis (EDA) - Quick Revision Notes

---

# What is EDA?

Exploratory Data Analysis (EDA) is the process of exploring, understanding, and summarizing data before building Machine Learning models.

Purpose

- Understand data
- Find patterns
- Detect anomalies
- Generate insights
- Prepare data for Machine Learning

---

# Types of EDA

## Univariate Analysis

One variable

Examples

- Age
- Fare

---

## Bivariate Analysis

Two variables

Examples

- Age vs Fare
- Gender vs Survival

---

## Multivariate Analysis

Three or more variables

Examples

- Passenger Class + Gender + Survival

---

# EDA Workflow

```text
Dataset
    ↓
Inspection
    ↓
Missing Values
    ↓
Duplicates
    ↓
Univariate Analysis
    ↓
Bivariate Analysis
    ↓
Multivariate Analysis
    ↓
Correlation
    ↓
Outliers
    ↓
Insights
```

---

# Useful Pandas Functions

```python
head()

tail()

shape

columns

dtypes

info()

describe()

value_counts()

groupby()

pivot_table()

crosstab()

corr()

isnull()

duplicated()
```

---

# Univariate Analysis

Statistics

- Mean
- Median
- Mode
- Variance
- Standard Deviation
- Skewness
- Kurtosis

---

# Bivariate Analysis

Methods

- Correlation
- Covariance
- GroupBy
- Crosstab
- Pivot Table

---

# Multivariate Analysis

Used for

- Multiple GroupBy
- Multiple Aggregations
- Multi-level Pivot Tables
- Business Insights

---

# Correlation

Range

```text
+1

Perfect Positive

---------------

0

No Correlation

---------------

-1

Perfect Negative
```

Methods

- Pearson
- Spearman
- Kendall

---

# Multicollinearity

Occurs when independent variables are highly correlated.

Rule

```text
Correlation > 0.80
```

Detection

```python
corr()

VIF
```

---

# Outlier Detection

Methods

- IQR
- Z-Score

Solutions

- Remove
- Cap
- Transform

---

# Important Visualizations

- Histogram
- Count Plot
- Box Plot
- Violin Plot
- Scatter Plot
- Pair Plot
- Heatmap
- Strip Plot
- Swarm Plot

---

# Feature Relationships

Useful Techniques

- Correlation
- Pair Plot
- Scatter Plot
- GroupBy
- Pivot Table

---

# Common Business Insights

- Which customers spend more?
- Which category performs better?
- Which features influence the target?
- Which variables are highly correlated?
- Which groups perform better?

---

# Common Errors

- Skipping EDA before Machine Learning
- Ignoring missing values
- Ignoring duplicate records
- Correlation does not imply causation
- Removing outliers without investigation
- Depending on a single visualization
- Ignoring business understanding

---

# Important Libraries

```python
pandas

numpy

matplotlib

seaborn

scipy

statsmodels
```

---

# Frequently Used Functions

```python
describe()

corr()

groupby()

pivot_table()

crosstab()

value_counts()

unique()

nunique()

mean()

median()

mode()

var()

std()

skew()

kurt()
```

---

# Interview Questions

1. What is EDA?
2. Why is EDA important?
3. What are the types of EDA?
4. Difference between Univariate and Bivariate Analysis?
5. What is Correlation?
6. What is Multicollinearity?
7. What is VIF?
8. Which plots are commonly used in EDA?
9. Why are business insights important?
10. Why should EDA be performed before Machine Learning?

---

# Revision Flow

```text
Dataset
    ↓
Inspection
    ↓
Statistics
    ↓
Visualization
    ↓
Correlation
    ↓
Outliers
    ↓
Business Insights
    ↓
Machine Learning
```

---

# Remember

- EDA is the foundation of every Data Science project.
- Always understand the data before modeling.
- Use both statistics and visualizations.
- Generate meaningful business insights.
- Good EDA leads to better feature engineering and better Machine Learning models.