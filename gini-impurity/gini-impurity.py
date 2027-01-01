def gini_impurity(y_left, y_right):
    def node_impurity(labels):
        if len(labels) == 0:
            return 0.0
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        sum_of_squares = 0.0
        for count in counts.values():
            proportion = count / len(labels)
            sum_of_squares += proportion ** 2
        return 1.0 - sum_of_squares

    n_left = len(y_left)
    n_right = len(y_right)
    total = n_left + n_right
    if total == 0:
        return 0.0
    return (n_left * node_impurity(y_left) + n_right * node_impurity(y_right)) / total
