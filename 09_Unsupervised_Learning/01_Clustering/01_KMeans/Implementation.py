"""
=========================================================
K-MEANS CLUSTERING IMPLEMENTATION FROM SCRATCH
=========================================================

Steps of K-Means Algorithm

1. Import required libraries.
2. Create or load dataset.
3. Choose the number of clusters (K).
4. Randomly initialize K centroids.
5. Repeat until convergence:
      a. Calculate distance of every point from each centroid.
      b. Assign every point to the nearest centroid.
      c. Calculate new centroid by taking mean of all
         points belonging to that cluster.
      d. Compare old and new centroids.
         If centroids do not change -> Stop.
6. Display final clusters and centroids.

Author : Vinita Patil
=========================================================
"""

# --------------------------------------------------------
# STEP 1 : Import Required Libraries
# --------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------
# STEP 2 : Create Sample Dataset
# --------------------------------------------------------
# Here we are manually creating two-dimensional data.
# Each row represents one data point (x, y).

X = np.array([
    [1, 2],
    [2, 1],
    [2, 3],
    [3, 2],
    [8, 8],
    [9, 8],
    [8, 9],
    [9, 9],
    [15, 1],
    [16, 2],
    [15, 3],
    [16, 1]
])


# --------------------------------------------------------
# STEP 3 : Specify Number of Clusters
# --------------------------------------------------------

K = 3


# --------------------------------------------------------
# STEP 4 : Randomly Select Initial Centroids
# --------------------------------------------------------
# We randomly choose K points from the dataset.
# replace=False ensures no duplicate centroids.

np.random.seed(42)

random_indices = np.random.choice(len(X), K, replace=False)

centroids = X[random_indices]

print("Initial Centroids")
print(centroids)


# --------------------------------------------------------
# STEP 5 : Repeat Until Convergence
# --------------------------------------------------------

max_iterations = 100

for iteration in range(max_iterations):

    print("\nIteration :", iteration + 1)

    # --------------------------------------------
    # Calculate Euclidean Distance
    # --------------------------------------------
    #
    # Shape Explanation
    #
    # X[:, np.newaxis]
    # converts (12,2) into (12,1,2)
    #
    # centroids
    # (3,2)
    #
    # Broadcasting creates
    # (12,3,2)
    #
    # Then norm calculates distance along axis=2
    #
    # Final distance matrix
    # (12,3)
    #
    # Each row contains distance from one point
    # to every centroid.
    #

    distances = np.linalg.norm(
        X[:, np.newaxis] - centroids,
        axis=2
    )

    # --------------------------------------------
    # Assign Cluster Labels
    # --------------------------------------------
    #
    # For every point,
    # choose the centroid having minimum distance.
    #

    labels = np.argmin(distances, axis=1)

    # Print cluster assignment

    print("Cluster Labels:")
    print(labels)

    # --------------------------------------------
    # Save Old Centroids
    # --------------------------------------------

    old_centroids = centroids.copy()

    # --------------------------------------------
    # Compute New Centroids
    # --------------------------------------------

    new_centroids = []

    for cluster in range(K):

        # Select all points belonging to current cluster

        cluster_points = X[labels == cluster]

        # If cluster becomes empty,
        # keep previous centroid.

        if len(cluster_points) == 0:
            new_centroids.append(old_centroids[cluster])

        else:

            # Mean of all coordinates

            new_centroids.append(cluster_points.mean(axis=0))

    centroids = np.array(new_centroids)

    print("\nUpdated Centroids")
    print(centroids)

    # --------------------------------------------
    # Check Convergence
    # --------------------------------------------
    #
    # If old and new centroids are same,
    # algorithm has converged.
    #

    if np.allclose(old_centroids, centroids):

        print("\nAlgorithm Converged")
        break


# --------------------------------------------------------
# STEP 6 : Display Final Results
# --------------------------------------------------------

print("\nFinal Centroids")
print(centroids)

print("\nFinal Cluster Labels")
print(labels)


# --------------------------------------------------------
# STEP 7 : Plot Clusters
# --------------------------------------------------------

colors = ['red', 'green', 'blue']

plt.figure(figsize=(8,6))

for cluster in range(K):

    points = X[labels == cluster]

    plt.scatter(
        points[:,0],
        points[:,1],
        color=colors[cluster],
        label=f'Cluster {cluster+1}'
    )

# Plot centroids

plt.scatter(
    centroids[:,0],
    centroids[:,1],
    color='black',
    marker='X',
    s=250,
    label='Centroids'
)

plt.title("K-Means Clustering")

plt.xlabel("Feature 1")

plt.ylabel("Feature 2")

plt.legend()

plt.grid(True)

plt.show()