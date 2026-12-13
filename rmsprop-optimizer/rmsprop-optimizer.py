import math

def rmsprop_step(w, g, s, lr=0.001, beta=0.9, eps=1e-8):
    """
    Perform one RMSProp update step.
    """
    def update(w_item, g_item, s_item):
        if isinstance(w_item, list):
            new_w, new_s = [], []
            for i in range(len(w_item)):
                w_value, s_value = update(w_item[i], g_item[i], s_item[i])
                new_w.append(w_value)
                new_s.append(s_value)
            return new_w, new_s
        s_new = beta * s_item + (1 - beta) * g_item ** 2
        w_new = w_item - lr / math.sqrt(s_new + eps) * g_item
        return round(w_new, 6), round(s_new, 6)

    return update(w, g, s)
