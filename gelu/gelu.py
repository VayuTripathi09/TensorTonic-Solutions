import math
import numpy as np

def gelu(x):
    def apply(value):
        if hasattr(value, "__len__"):
            return [apply(item) for item in value]
        return 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))

    return np.array(apply(x), dtype=float)
