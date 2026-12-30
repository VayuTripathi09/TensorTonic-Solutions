import math
import numpy as np

def knn_distance(X_train, X_test, k):
    def as_rows(samples):
        rows = []
        for sample in samples:
            if isinstance(sample, list):
                rows.append(sample)
            else:
                rows.append([sample])
        return rows

    train = as_rows(X_train)
    test = as_rows(X_test)
    neighbors = []
    for point in test:
        distances = []
        for index in range(len(train)):
            total = 0.0
            for j in range(len(point)):
                difference = point[j] - train[index][j]
                total += difference * difference
            distances.append((math.sqrt(total), index))
        distances.sort()
        row = []
        for distance, index in distances[:k]:
            row.append(index)
        while len(row) < k:
            row.append(-1)
        neighbors.append(row)
    return np.array(neighbors, dtype=int).reshape(len(test), k)
