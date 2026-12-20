import numpy as np
from .utils import prewarping, bilinear_transform, validate_specs


def design_butterworth(w_p, w_s, delta_p, delta_s, Ts, scale=2.0):
    validate_specs(w_p, w_s, delta_p, delta_s, Ts)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Bilinear scale must be positive")

    Omega_p = prewarping(w_p, Ts, scale)
    Omega_s = prewarping(w_s, Ts, scale)

    pass_min = 1 - delta_p
    pass_ratio = (1 - pass_min**2) / pass_min**2
    stop_ratio = (1 - delta_s**2) / delta_s**2

    M = int(np.ceil(np.log(stop_ratio / pass_ratio)
                    / (2 * np.log(Omega_s / Omega_p))))
    Omega_c = Omega_p / pass_ratio**(1 / (2 * M))

    m = np.arange(1, M + 1)
    angles = (M + 2 * m - 1) * np.pi / (2 * M)
    analog_poles = Omega_c * np.exp(1j * angles)

    return bilinear_transform(analog_poles, Ts, scale)


def design_butterworth_with_gain(w_p, w_s, delta_p, delta_s, Ts):
    gain = 1 + delta_p

    # Phase 4: normalize the required passband [1, gain] to unit DC gain.
    normalized_delta_p = 1 - 1 / gain
    zeros, poles, k = design_butterworth(
        w_p, w_s, normalized_delta_p, delta_s / gain, Ts
    )
    return zeros, poles, k * gain
