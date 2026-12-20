from scipy import signal
from .utils import tolerance_db, validate_specs


def design_chebyshev1(w_p, w_s, delta_p, delta_s, Ts, order=None):
    validate_specs(w_p, w_s, delta_p, delta_s, Ts)
    Rp, Rs = tolerance_db(delta_p, delta_s)

    if order is None:
        order, _ = signal.cheb1ord(w_p, w_s, Rp, Rs)

    return signal.cheby1(order, Rp, w_p, output="zpk")


def design_chebyshev2(w_p, w_s, delta_p, delta_s, Ts, order=None):
    validate_specs(w_p, w_s, delta_p, delta_s, Ts)
    Rp, Rs = tolerance_db(delta_p, delta_s)

    if order is None:
        order, _ = signal.cheb2ord(w_p, w_s, Rp, Rs)

    # Keep the original MATLAB stopband edge instead of SciPy's adjusted Wn.
    return signal.cheby2(order, Rs, w_s, output="zpk")
