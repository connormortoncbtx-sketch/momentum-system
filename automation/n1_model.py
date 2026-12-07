"""
automation/n1_model.py -- the N1 pooled late-move model (research/condor_pooled_nn.py) in plain numpy, for the live
shadow. Weights: models/n1/n1_{14,15}.npz (trained on 61 non-SPY instruments 2017-21; SPY never seen).
features(): from SPY 5-minute bars -> the model's inputs, built exactly as in training.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(hour):
    z = np.load(os.path.join(ROOT, "models", "n1", f"n1_{hour}.npz"))
    return {k: z[k] for k in z.files}


def _conv(x, w, b):                       # x (C_in, L), w (C_out, C_in, K), 'same' padding
    k = w.shape[2]; p = k // 2
    xp = np.pad(x, ((0, 0), (p, p)))
    cols = np.stack([xp[:, i:i + x.shape[1]] for i in range(k)], 2)        # (C_in, L, K)
    return np.einsum("ilk,oik->ol", cols, w) + b[:, None]


def _pool(x, out=4):                      # torch AdaptiveAvgPool1d
    L = x.shape[1]
    return np.stack([x[:, (i * L) // out: -(-((i + 1) * L) // out)].mean(1) for i in range(out)], 1)


def predict(m, X, S):
    """X (2, n), S (8,) -> predicted log abnormal move into the close."""
    h = np.maximum(_conv(X, m["c_0_weight"], m["c_0_bias"]), 0)
    h = np.maximum(_conv(h, m["c_2_weight"], m["c_2_bias"]), 0)
    z = np.r_[_pool(h).reshape(-1), S]
    z = np.maximum(m["h_0_weight"] @ z + m["h_0_bias"], 0)
    return float((m["h_3_weight"] @ z + m["h_3_bias"])[0])


def features(days, n, vix_ratio):
    """days: list of (date, O, H, L, C) arrays of 78 five-minute bars, oldest first, the LAST one is today (it needs
    only its first n bars). Needs >= 21 days. vix_ratio: prior VIX close / its 20-day mean (known at the open)."""
    prev = days[-21:-1]
    rng20 = float(np.mean([(H.max() - L.min()) / O[0] for _, O, H, L, C in prev]))
    _, O, H, L, C = days[-1]
    o = O[0]; prevc = prev[-1][4][-1]
    r = np.diff(np.r_[o, C[:n]]) / np.r_[o, C[:n - 1]] / rng20
    hl = (H[:n] - L[:n]) / o / rng20
    rso = (H[:n].max() - L[:n].min()) / o / rng20
    gap = (o / prevc - 1) / rng20
    wd = np.zeros(5); wd[min(days[-1][0].weekday(), 4)] = 1
    return np.stack([r, hl]).astype(np.float32), np.r_[rso, gap, vix_ratio, wd].astype(np.float32), rso
