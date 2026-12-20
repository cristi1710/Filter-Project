import matplotlib.pyplot as plt
import numpy as np

from config import W_P, W_S, DELTA_P, DELTA_S, TS
from filter_design import design_butterworth_with_gain
from filter_design.utils import compute_frequency_response, check_specs, magnitude_db
from filter_design.plotting import draw_limits, save_figure


def main():
    filter_zpk = design_butterworth_with_gain(W_P, W_S, DELTA_P, DELTA_S, TS)
    H, w = compute_frequency_response(filter_zpk)
    ok, min_pass, max_pass, max_stop = check_specs(
        filter_zpk, W_P, W_S, DELTA_P, DELTA_S, pass_min=1.0
    )
    print("Phase 4: Butterworth with prescribed DC gain")
    print("Order:", len(filter_zpk[1]))
    print(f"Target gain: {1 + DELTA_P:.8f}")
    print(f"Measured gain: {abs(H[0]):.8f}")
    print("Specifications satisfied:", ok)
    print(f"Passband: {min_pass:.6f} to {max_pass:.6f}, stopband max: {max_stop:.6f}")

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    axes[0].plot(w, np.abs(H))
    axes[0].axhline(1, color="green", linestyle=":")
    axes[0].axhline(1 + DELTA_P, color="green", linestyle=":")
    axes[0].axhline(DELTA_S, color="red", linestyle=":")
    axes[0].axvline(W_P, color="gray", linestyle="--")
    axes[0].axvline(W_S, color="gray", linestyle="--")
    axes[0].set(ylabel="Magnitude", ylim=(0, 1.2), title="Specified DC gain")

    axes[1].plot(w, magnitude_db(H))
    draw_limits(axes[1], W_P, W_S, DELTA_P, DELTA_S, pass_min=1.0)
    axes[1].set(ylabel="Magnitude (dB)", ylim=(-80, 5))

    for ax in axes:
        ax.set(xlim=(0, 1), xlabel="Normalized frequency (×π rad/sample)")
        ax.grid(alpha=0.3)

    save_figure(fig, "phase4_butterworth_gain.png")


if __name__ == "__main__":
    main()
