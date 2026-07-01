"""
===========================================================================
                    NUMPY MINI PROJECT

                STUDENT RESULT ANALYSIS SYSTEM

Author : Vinita Patil

Concepts Covered

- Arrays
- Indexing
- Slicing
- Aggregation
- Statistics
- Reshaping
- Random Module
- File Handling

===========================================================================
"""

# ==========================================================================
# Import NumPy
# ==========================================================================

import numpy as np

print("="*75)
print("           STUDENT RESULT ANALYSIS SYSTEM")
print("="*75)

# ==========================================================================
# Generate Dataset
# ==========================================================================

np.random.seed(10)

students = 100

roll_no = np.arange(1, students+1)

maths = np.random.randint(35,101,students)

science = np.random.randint(35,101,students)

english = np.random.randint(35,101,students)

# ==========================================================================
# Combine Dataset
# ==========================================================================

dataset = np.column_stack((
    roll_no,
    maths,
    science,
    english
))

print("\nFirst 10 Students\n")

print(dataset[:10])

# ==========================================================================
# Dataset Information
# ==========================================================================

print("\nDataset Shape :",dataset.shape)

print("Dataset Size :",dataset.size)

print("Dimensions :",dataset.ndim)

print("Datatype :",dataset.dtype)

# ==========================================================================
# Total Marks
# ==========================================================================

total = maths + science + english

average = total/3

# ==========================================================================
# Grade Calculation
# ==========================================================================

grades = np.empty(students,dtype="<U2")

grades[average>=90] = "A+"

grades[(average>=80)&(average<90)] = "A"

grades[(average>=70)&(average<80)] = "B"

grades[(average>=60)&(average<70)] = "C"

grades[(average>=50)&(average<60)] = "D"

grades[average<50] = "F"

# ==========================================================================
# Statistics
# ==========================================================================

print("\n================ OVERALL STATISTICS ================\n")

print("Highest Maths Marks :",np.max(maths))

print("Lowest Maths Marks :",np.min(maths))

print("Average Maths :",round(np.mean(maths),2))

print()

print("Highest Science :",np.max(science))

print("Lowest Science :",np.min(science))

print("Average Science :",round(np.mean(science),2))

print()

print("Highest English :",np.max(english))

print("Lowest English :",np.min(english))

print("Average English :",round(np.mean(english),2))

# ==========================================================================
# Overall Toppers
# ==========================================================================

highest = np.max(total)

index = np.argmax(total)

print("\n================ TOPPER ================\n")

print("Roll Number :",roll_no[index])

print("Total Marks :",highest)

print("Average :",round(average[index],2))

print("Grade :",grades[index])

# ==========================================================================
# Failed Students
# ==========================================================================

failed = dataset[
    (maths<35)|
    (science<35)|
    (english<35)
]

print("\nFailed Students :",len(failed))

# ==========================================================================
# Grade Count
# ==========================================================================

print("\n================ GRADE DISTRIBUTION ================\n")

unique,counts = np.unique(grades,return_counts=True)

for g,c in zip(unique,counts):

    print(g,"=",c)

# ==========================================================================
# Students Above 80%
# ==========================================================================

excellent = dataset[average>=80]

print("\nStudents Scoring Above 80% :",len(excellent))

# ==========================================================================
# Subject Wise Toppers
# ==========================================================================

print("\n================ SUBJECT TOPPERS ================\n")

print("Maths Roll No :",roll_no[np.argmax(maths)])

print("Science Roll No :",roll_no[np.argmax(science)])

print("English Roll No :",roll_no[np.argmax(english)])

# ==========================================================================
# Subject Wise Average
# ==========================================================================

print("\n================ SUBJECT AVERAGE ================\n")

print("Maths :",round(np.mean(maths),2))

print("Science :",round(np.mean(science),2))

print("English :",round(np.mean(english),2))

# ==========================================================================
# Save Report
# ==========================================================================

report = np.column_stack((
    roll_no,
    maths,
    science,
    english,
    total,
    average
))

np.savetxt(
    "Student_Report.csv",
    report,
    delimiter=",",
    fmt="%.2f",
    header="Roll,Maths,Science,English,Total,Average",
    comments=""
)

print("\nCSV File Saved Successfully.")

# ==========================================================================
# Summary
# ==========================================================================

print("\n================ PROJECT SUMMARY ================\n")

print("Total Students :",students)

print("Overall Average :",round(np.mean(average),2))

print("Highest Percentage :",round(np.max(average),2))

print("Lowest Percentage :",round(np.min(average),2))

print("Standard Deviation :",round(np.std(average),2))

print("Variance :",round(np.var(average),2))

print("\nProject Completed Successfully.")

# ==========================================================================
# Interview Questions
# ==========================================================================

"""
1. Why is NumPy used instead of Python Lists?

2. Why is np.column_stack() used?

3. Why is np.argmax() used?

4. Difference between max() and argmax()?

5. Why use np.unique(return_counts=True)?

6. Why use np.random.seed()?

7. Which NumPy concepts are used in this project?

8. How can this project be improved?

9. How would you visualize this data?

10. Which ML algorithm can be applied to this dataset?
"""

# ==========================================================================
# Future Improvements
# ==========================================================================

"""
- Add Pandas
- Add Matplotlib
- Add Seaborn
- Generate PDF Report
- Predict Student Performance
- Create Dashboard using Streamlit
- Build Flask API
- Store Data in SQL Database
"""

print("\nEnd of Mini Project")