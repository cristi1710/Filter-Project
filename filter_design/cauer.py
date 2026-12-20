from scipy import signal
from .utils import tolerance_db, validate_specs


def design_cauer(w_p, w_s, delta_p, delta_s, Ts):
    validate_specs(w_p, w_s, delta_p, delta_s, Ts)
    Rp, Rs = tolerance_db(delta_p, delta_s)
    order, Wn = signal.ellipord(w_p, w_s, Rp, Rs)
    return signal.ellip(order, Rp, Rs, Wn, output="zpk")
