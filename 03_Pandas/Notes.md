# Pandas Quick Notes

## What is Pandas?

Pandas is a Python library used for

- Data Cleaning
- Data Analysis
- Data Manipulation

---

## Why Pandas?

Python Lists - NO

NumPy Arrays - NO

Pandas DataFrame - YES

Easy Data Handling

---

## Main Objects

Series

↓

One-Dimensional

Example

Age

Marks

Salary

----------------------------

DataFrame

↓

Two-Dimensional

Rows × Columns

Similar to Excel Sheet

---

## Import

```python
import pandas as pd
```

---

## Read CSV

```python
pd.read_csv("students.csv")
```

---

## First Rows

```python
df.head()
```

---

## Last Rows

```python
df.tail()
```

---

## Shape

```python
df.shape
```

---

## Columns

```python
df.columns
```

---

## Data Types

```python
df.dtypes
```

---

## Summary

```python
df.describe()
```

---

## Missing Values

```python
df.isnull().sum()
```

---

## Interview Questions

1. What is Pandas?

2. Difference between Series and DataFrame?

3. Why is Pandas used in Machine Learning?

4. Difference between NumPy and Pandas?

5. What is DataFrame?