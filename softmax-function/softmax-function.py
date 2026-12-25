import math
import numpy as np

def softmax(x):
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    def softmax_row(row):
        largest = row[0]
        for value in row:
            if value > largest:
                largest = value
        exp_values = []
        total = 0.0
        for value in row:
            exp_value = math.exp(value - largest)
            exp_values.append(exp_value)
            total += exp_value
        return [exp_value / total for exp_value in exp_values]

    if isinstance(x[0], list):
        return np.array([softmax_row(row) for row in x])
    return np.array(softmax_row(x))
