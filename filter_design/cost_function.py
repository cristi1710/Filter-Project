import numpy as np
from scipy import signal
from .utils import compute_frequency_response, compute_group_delay


def compute_J(filter_zpk, w_p, w_s):
    zeros, poles, gain = filter_zpk
    M = len(poles)
    rho = np.max(np.abs(poles))

    if not np.isfinite(rho) or rho >= 1:
        raise ValueError("The filter must be stable before ranking")

    H, w = compute_frequency_response(filter_zpk)
    magnitude = np.abs(H)

    passband = magnitude[w <= w_p]
    stopband = magnitude[w >= w_s]
    rmse_pass = np.sqrt(np.mean((passband - 1)**2))
    rmse_stop = np.sqrt(np.mean(stopband**2))

    group_delay = compute_group_delay(filter_zpk, w[w <= w_p])

    # Same 100-sample pulse and sample standard deviation as in MATLAB.
    pulse = np.concatenate((np.ones(100), np.zeros(100)))
    response = signal.sosfilt(signal.zpk2sos(zeros, poles, gain), pulse)
    overshoot = max(0, np.max(response) - 1)

    J_order = 2 * M
    J_freq = 50 * (rmse_pass + 0.1 * rmse_stop)
    J_phase = 20 * np.std(group_delay, ddof=1) / np.mean(group_delay)
    J_stab = 10 / (1 - rho + np.finfo(float).eps)
    J_trans = 20 * overshoot

    J = J_order + J_freq + J_phase + J_stab + J_trans

    return {
        "M": M, "rho": float(rho), "J_order": float(J_order),
        "J_freq": float(J_freq), "J_phase": float(J_phase),
        "J_stab": float(J_stab), "J_trans": float(J_trans), "J": float(J)
    }


def rank_filters(filters, w_p, w_s):
    results = []

    for name in filters:
        scores = compute_J(filters[name], w_p, w_s)
        scores["name"] = name
        results.append(scores)

    return sorted(results, key=lambda scores: scores["J"])
