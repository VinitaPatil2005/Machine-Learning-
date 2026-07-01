"""
======================================================================
                    NUMPY FILE INPUT / OUTPUT
======================================================================
"""

"""
What is File Input/Output?
--------------------------

File Input/Output means

- Reading data from files
- Writing data into files

Instead of creating arrays manually every time,
we can save them and load them whenever required.

Applications

- Saving Datasets
- Loading Datasets
- Model Input
- Data Backup
- Scientific Computing
"""

# ====================================================================
# Import NumPy
# ====================================================================

import numpy as np


"""
======================================================================
                    Creating Sample Array
======================================================================
"""

marks = np.array([85,92,78,90,88])

print("Original Array")

print(marks)

print()


"""
======================================================================
                    np.save()
======================================================================
"""

"""
Definition

Saves array into binary (.npy) format.

Syntax

np.save(filename,array)

Extension

.npy
"""

np.save("marks.npy",marks)

print("Array Saved Successfully.")

print()


"""
======================================================================
                    np.load()
======================================================================
"""

"""
Definition

Loads .npy file.

Syntax

np.load(filename)
"""

loaded = np.load("marks.npy")

print("Loaded Array")

print(loaded)

print()


"""
======================================================================
                    np.savez()
======================================================================
"""

"""
Definition

Stores multiple arrays
inside one file.

Extension

.npz
"""

roll = np.array([101,102,103,104])

marks = np.array([75,80,92,88])

np.savez(

"students.npz",

roll=roll,

marks=marks

)

print("Multiple Arrays Saved.")

print()


"""
======================================================================
                    Loading NPZ File
======================================================================
"""

data = np.load("students.npz")

print(data.files)

print()

print("Roll Numbers")

print(data["roll"])

print()

print("Marks")

print(data["marks"])

print()


"""
======================================================================
                    np.savetxt()
======================================================================
"""

"""
Definition

Saves array into text file.

Useful for

CSV

TXT

Syntax

np.savetxt(filename,array)
"""

array = np.array([10,20,30,40])

np.savetxt(

"numbers.txt",

array,

fmt="%d"

)

print("Text File Saved.")

print()


"""
======================================================================
                    Saving CSV File
======================================================================
"""

student_data = np.array([

[101,85],

[102,92],

[103,76],

[104,89]

])

np.savetxt(

"students.csv",

student_data,

delimiter=",",

fmt="%d"

)

print("CSV Saved.")

print()


"""
======================================================================
                    np.loadtxt()
======================================================================
"""

"""
Definition

Reads text files.

Syntax

np.loadtxt(filename)
"""

loaded = np.loadtxt(

"students.csv",

delimiter=","

)

print("CSV Loaded")

print(loaded)

print()


"""
======================================================================
                    genfromtxt()
======================================================================
"""

"""
Definition

Loads files with missing values.

Unlike loadtxt(),

genfromtxt()

can handle missing data.
"""

"""
Example

Suppose

1,2

3,

5,6

genfromtxt()

can still read the file.
"""

print("Syntax Only")

print("""

np.genfromtxt(

filename,

delimiter=","

)

""")

print()


"""
======================================================================
                    Real World Example
======================================================================

Suppose

A hospital has

5000 patient records.

Instead of creating arrays manually,

Hospital stores data in

patients.csv

Machine Learning

↓

Loads CSV

↓

Train Model

↓

Predict Disease
"""

patients = np.random.randint(

1,

100,

(5,4)

)

np.savetxt(

"patients.csv",

patients,

delimiter=",",

fmt="%d"

)

loaded = np.loadtxt(

"patients.csv",

delimiter=","

)

print(loaded)

print()


"""
======================================================================
                    Interview Questions
======================================================================

1.

Difference between

save()

and

savez()?

2.

Difference between

load()

and

loadtxt()?

3.

What is NPY file?

4.

What is NPZ file?

5.

Difference between Binary and CSV?

6.

Why use genfromtxt()?

7.

Can NumPy read CSV?

8.

How to save multiple arrays?

9.

Which format is faster?

10.

Applications of File I/O in ML?

======================================================================
                            END OF FILE
======================================================================
"""