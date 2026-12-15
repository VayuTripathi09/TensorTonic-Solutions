import math
import numpy as np

def adamw_step(w, m, v, grad, lr=0.001, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8):
    if isinstance(w[0], list):
        rows = []
        for i in range(len(w)):
            rows.append(adamw_step(w[i], m[i], v[i], grad[i], lr, beta1, beta2, weight_decay, eps))
        return {
            "new_w": np.array([row["new_w"] for row in rows]),
            "new_m": np.array([row["new_m"] for row in rows]),
            "new_v": np.array([row["new_v"] for row in rows]),
        }
    new_w = []
    new_m = []
    new_v = []
    for w_i, m_i, v_i, g_i in zip(w, m, v, grad):
        m_i = beta1 * m_i + (1.0 - beta1) * g_i
        v_i = beta2 * v_i + (1.0 - beta2) * g_i * g_i
        new_m.append(m_i)
        new_v.append(v_i)
        new_w.append(w_i - lr * m_i / (math.sqrt(v_i) + eps) - lr * weight_decay * w_i)
    return {
        "new_w": np.array(new_w, dtype=float),
        "new_m": np.array(new_m, dtype=float),
        "new_v": np.array(new_v, dtype=float),
    }
