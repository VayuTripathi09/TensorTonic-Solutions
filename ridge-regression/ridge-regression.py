def ridge_regression(X, y, lam):
    """
    Returns the ridge-regression weight vector.
    """
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, target in zip(X, y):
        for i in range(d):
            b[i] += row[i] * target
            for j in range(d):
                A[i][j] += row[i] * row[j]
    for i in range(d):
        A[i][i] += lam

    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(A[r][col]))
        A[col], A[pivot] = A[pivot], A[col]
        b[col], b[pivot] = b[pivot], b[col]
        for r in range(col + 1, d):
            factor = A[r][col] / A[col][col]
            b[r] -= factor * b[col]
            for j in range(col, d):
                A[r][j] -= factor * A[col][j]

    w = [0.0] * d
    for i in range(d - 1, -1, -1):
        known = sum(A[i][j] * w[j] for j in range(i + 1, d))
        w[i] = float((b[i] - known) / A[i][i])
    return w
