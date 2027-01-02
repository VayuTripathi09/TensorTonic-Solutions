import math

def information_gain(y, split_mask):
    def entropy(labels):
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        total = 0.0
        for count in counts.values():
            proportion = count / len(labels)
            total -= proportion * math.log2(proportion)
        return total

    left = []
    right = []
    for label, goes_left in zip(y, split_mask):
        if goes_left:
            left.append(label)
        else:
            right.append(label)
    if len(left) == 0 or len(right) == 0:
        return 0.0
    weighted = (len(left) * entropy(left) + len(right) * entropy(right)) / len(y)
    return entropy(y) - weighted
