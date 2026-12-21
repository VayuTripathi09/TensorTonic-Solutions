import math

def kl_divergence(p, q, eps=1e-12):
    total = 0.0
    for p_value, q_value in zip(p, q):
        if p_value > 0:
            q_safe = max(q_value, eps)
            total += p_value * math.log(p_value / q_safe)
    return total
