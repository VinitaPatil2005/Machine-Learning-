"""
===========================================================================
                    DATE AND TIME FEATURES
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
Topics Covered

- What are Date & Time Features?
- pd.to_datetime()
- Year, Month, Day
- Day of Week
- Week of Year
- Quarter
- Month Name
- Weekend Feature
- Time Difference
- Feature Extraction

===========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("                  DATE AND TIME FEATURES")
print("="*80)
print()

# ==========================================================================
# Sample Dataset
# ==========================================================================

df = pd.DataFrame({

    "Order_Date":[

        "2025-01-05",
        "2025-02-14",
        "2025-03-20",
        "2025-05-10",
        "2025-07-01",
        "2025-09-15",
        "2025-12-25"

    ]

})

print("Original Data")
print(df)
print()

"""
===========================================================================
WHAT ARE DATE & TIME FEATURES?
===========================================================================

Date columns contain valuable information.

From a single date we can extract

- Year
- Month
- Day
- Quarter
- Week
- Day Name
- Month Name
- Weekend
- Time Difference

These engineered features often improve
Machine Learning models.
"""

# ==========================================================================
# Convert to Datetime
# ==========================================================================

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

print(df.dtypes)
print()

# ==========================================================================
# Extract Features
# ==========================================================================

df["Year"] = df["Order_Date"].dt.year
df["Month"] = df["Order_Date"].dt.month
df["Day"] = df["Order_Date"].dt.day
df["Quarter"] = df["Order_Date"].dt.quarter
df["Week"] = df["Order_Date"].dt.isocalendar().week.astype(int)
df["Day_of_Week"] = df["Order_Date"].dt.dayofweek
df["Day_Name"] = df["Order_Date"].dt.day_name()
df["Month_Name"] = df["Order_Date"].dt.month_name()
df["Is_Weekend"] = df["Day_of_Week"].isin([5,6]).astype(int)

print(df)
print()

# ==========================================================================
# Days Since Earliest Date
# ==========================================================================

first_date = df["Order_Date"].min()

df["Days_Since_First_Order"] = (
    df["Order_Date"] - first_date
).dt.days

print(df[["Order_Date","Days_Since_First_Order"]])
print()

# ==========================================================================
# Visualizations
# ==========================================================================

plt.figure(figsize=(7,4))
sns.countplot(data=df,x="Month_Name",
              order=df["Month_Name"].value_counts().index)
plt.xticks(rotation=30)
plt.title("Orders by Month")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
sns.countplot(data=df,x="Day_Name",
              order=[
                  "Monday","Tuesday","Wednesday",
                  "Thursday","Friday","Saturday","Sunday"
              ])
plt.xticks(rotation=20)
plt.title("Orders by Day")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(data=df,x="Is_Weekend")
plt.title("Weekend Orders")
plt.tight_layout()
plt.show()

"""
===========================================================================
REAL WORLD EXAMPLES
===========================================================================

E-Commerce

Order Date

↓

Year
Month
Weekend

----------------------------------------

Banking

Transaction Date

↓

Quarter
Week
Business Day

----------------------------------------

Hospital

Admission Date

↓

Length of Stay
Admission Month

----------------------------------------

Weather

Timestamp

↓

Season
Hour
Week

===========================================================================
"""

"""
===========================================================================
BEST PRACTICES
===========================================================================

- Convert text to datetime before extraction.
- Handle invalid dates using errors="coerce".
- Extract only useful features.
- Use domain knowledge.
- Avoid duplicate date features.
"""

"""
===========================================================================
ERRORS
===========================================================================

1. Do not treat date columns as plain strings.
2. Handle missing or invalid dates.
3. Avoid extracting unnecessary features.
4. Consider time zones when required.
5. Validate date formats before parsing.
"""

"""
===========================================================================
MEMORY TIPS
===========================================================================

to_datetime()
↓
Convert Date

dt.year
↓
Year

dt.month
↓
Month

dt.day_name()
↓
Weekday

Weekend
↓
Saturday or Sunday
"""

"""
===========================================================================
INTERVIEW QUESTIONS
===========================================================================

1. Why convert strings to datetime?
2. What is pd.to_datetime()?
3. How do you extract Year and Month?
4. How do you identify weekends?
5. What is Quarter?
6. What is Week of Year?
7. Why engineer date features?
8. How do you calculate date differences?
9. How do you handle invalid dates?
10. Give real-world examples of date feature engineering.
"""
