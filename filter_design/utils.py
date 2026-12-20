import numpy as np
from scipy import signal


def prewarping(w, Ts, scale=2.0):
    return scale / Ts * np.tan(w * np.pi / 2)


def bilinear_transform(analog_poles, Ts, scale=2.0):
    normalized_poles = analog_poles * Ts
    digital_poles = (scale + normalized_poles) / (scale - normalized_poles)
    digital_zeros = -np.ones(len(analog_poles))
    gain = np.real(np.prod(-normalized_poles / (scale - normalized_poles)))
    return digital_zeros, digital_poles, gain


def frequency_grid(n_points=5000):
    return np.linspace(0, 1, n_points, endpoint=False)


def compute_frequency_response(filter_zpk, w=None):
    if w is None:
        w = frequency_grid()

    # SOS avoids ill-conditioned transfer-function polynomials at high orders.
    sos = signal.zpk2sos(*filter_zpk)
    _, H = signal.sosfreqz(sos, worN=w * np.pi)
    return H, w


def compute_group_delay(filter_zpk, w):
    sos = signal.zpk2sos(*filter_zpk)
    delay = np.zeros(len(w))

    # Group delays add when filter sections are cascaded.
    for section in sos:
        _, section_delay = signal.group_delay(
            (section[:3], section[3:]), w=w * np.pi
        )
        delay += section_delay

    return delay


def band_values(H, w, w_p, w_s):
    magnitude = np.abs(H)
    passband = magnitude[w <= w_p]
    stopband = magnitude[w >= w_s]
    return np.min(passband), np.max(passband), np.max(stopband)


def check_specs(filter_zpk, w_p, w_s, delta_p, delta_s, pass_min=None):
    # Include the exact band edges; allow only floating-point roundoff.
    w = np.unique(np.append(frequency_grid(), [w_p, w_s, 1.0]))
    H, w = compute_frequency_response(filter_zpk, w)
    min_pass, max_pass, max_stop = band_values(H, w, w_p, w_s)

    lower = 1 - delta_p if pass_min is None else pass_min
    tolerance = 1e-8
    ok = (min_pass >= lower - tolerance
          and max_pass <= 1 + delta_p + tolerance
          and max_stop <= delta_s + tolerance)
    return ok, min_pass, max_pass, max_stop


def validate_specs(w_p, w_s, delta_p, delta_s, Ts):
    if not 0 < w_p < w_s < 1:
        raise ValueError("Expected 0 < w_p < w_s < 1")
    if not 0 < delta_p < 1 or not 0 < delta_s < 1 - delta_p:
        raise ValueError("Invalid passband or stopband tolerance")
    if Ts <= 0 or not np.isfinite(Ts):
        raise ValueError("Sampling period must be positive")


def tolerance_db(delta_p, delta_s):
    return -20 * np.log10(1 - delta_p), -20 * np.log10(delta_s)


def magnitude_db(H):
    return 20 * np.log10(np.maximum(np.abs(H), 1e-12))
