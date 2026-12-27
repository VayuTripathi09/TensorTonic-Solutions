import math

def entropy_node(y):
    if len(y) == 0:
        return 0.0
    counts = {}
    for label in y:
        counts[label] = counts.get(label, 0) + 1
    entropy = 0.0
    for count in counts.values():
        probability = count / len(y)
        entropy -= probability * math.log2(probability)
    return entropy
