def hinge_loss(y_true, y_score, margin=1.0, reduction="mean"):
    total = 0.0
    for label, score in zip(y_true, y_score):
        loss = margin - label * score
        if loss > 0:
            total += loss
    if reduction == "mean":
        return total / len(y_true)
    return total
