"""
===========================================================================
                MERGING, JOINING AND CONCATENATION
===========================================================================

Author : Vinita Patil

Course : Data Science & Machine Learning

===========================================================================
"""

# ==========================================================================
# Import Pandas
# ==========================================================================

import pandas as pd

"""
===========================================================================
                SAMPLE DATASETS
===========================================================================
"""

employees = pd.DataFrame({

    "Emp_ID":[101,102,103,104],

    "Name":["Amit","Neha","Rahul","Sneha"],

    "Dept_ID":[1,2,1,3]

})

departments = pd.DataFrame({

    "Dept_ID":[1,2,3],

    "Department":["HR","IT","Finance"]

})

salary = pd.DataFrame({

    "Emp_ID":[101,102,103,104],

    "Salary":[50000,70000,60000,90000]

})

print("Employees")

print(employees)

print()

print("Departments")

print(departments)

print()

print("Salary")

print(salary)

print()


"""
===========================================================================
                        CONCAT()
===========================================================================

Combines DataFrames.

Syntax

pd.concat([df1,df2])
"""

df1 = pd.DataFrame({

    "Name":["Amit","Neha"]

})

df2 = pd.DataFrame({

    "Name":["Rahul","Sneha"]

})

print("="*70)
print("VERTICAL CONCAT")
print("="*70)

print(pd.concat([df1,df2]))

print()


"""
===========================================================================
                    Horizontal Concatenation
===========================================================================
"""

marks = pd.DataFrame({

    "Marks":[85,90]

})

print(pd.concat([df1,marks],axis=1))

print()


"""
===========================================================================
                        MERGE()
===========================================================================

Most important function.
Similar to SQL JOIN.

Syntax
pd.merge(left,right,on="Column")
"""

merged = pd.merge(

employees,
departments,
on="Dept_ID"

)

print("="*70)
print("INNER MERGE")
print("="*70)

print(merged)

print()


"""
===========================================================================
                        INNER JOIN
===========================================================================

Returns only matching rows.
"""

inner = pd.merge(

employees,
departments,

on="Dept_ID",
how="inner"

)

print(inner)

print()


"""
===========================================================================
                        LEFT JOIN
===========================================================================

Returns all rows from left DataFrame.
"""

left = pd.merge(

employees,
departments,

on="Dept_ID",
how="left"

)

print(left)

print()


"""
===========================================================================
                        RIGHT JOIN
===========================================================================

Returns all rows from right DataFrame.
"""

right = pd.merge(

employees,
departments,

on="Dept_ID",
how="right"

)

print(right)

print()


"""
===========================================================================
                        OUTER JOIN
===========================================================================

Returns all rows from both DataFrames.
"""

outer = pd.merge(

employees,
departments,

on="Dept_ID",
how="outer"

)

print(outer)

print()


"""
===========================================================================
                    MERGE MULTIPLE DATAFRAMES
===========================================================================
"""

employee_salary = pd.merge(

employees,
salary,

on="Emp_ID"

)

print(employee_salary)

print()


"""
===========================================================================
                    JOIN()
===========================================================================

join()

Joins DataFrames using index.
"""

emp = employees.set_index("Emp_ID")
sal = salary.set_index("Emp_ID")

print(emp.join(sal))
print()


"""
===========================================================================
                    MERGING TITANIC EXAMPLE
===========================================================================

Suppose

Passenger Details
Passenger Ticket Details
Passenger Cabin Details
Three different files

↓

Merge them

↓

Create one dataset

↓

Perform EDA

↓

Train ML Model

===========================================================================
                    REAL WORLD EXAMPLE
===========================================================================

Employee.csv

Employee_ID

Name

Department_ID

--------------------------------

Department.csv

Department_ID

Department_Name

--------------------------------

Salary.csv

Employee_ID

Salary

--------------------------------

Merge

↓

Complete Employee Dataset

===========================================================================
                    INTERVIEW QUESTIONS
===========================================================================

1.Difference between concat() and merge()?
2.Difference between merge() and join()?
3.What is Inner Join?
4.What is Left Join?
5.What is Right Join?
6.What is Outer Join?
7.How do you merge multiple DataFrames?
8.Why is merge() important?
9.What happens if key columns don't match?
10.When should you use concat()?

===========================================================================
"""