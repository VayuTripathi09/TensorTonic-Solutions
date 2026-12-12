import numpy as np

def nesterov_momentum_step(w, v, grad, lr=0.01, momentum=0.9):
    if isinstance(w[0], list):
        rows = []
        for i in range(len(w)):
            rows.append(nesterov_momentum_step(w[i], v[i], grad[i], lr, momentum))
        return {
            "new_w": np.array([row["new_w"] for row in rows]),
            "new_v": np.array([row["new_v"] for row in rows]),
        }
    new_w = []
    new_v = []
    for w_i, v_i, g_i in zip(w, v, grad):
        v_i = momentum * v_i + lr * g_i
        new_v.append(v_i)
        new_w.append(w_i - v_i)
    return {"new_w": np.array(new_w, dtype=float), "new_v": np.array(new_v, dtype=float)}
