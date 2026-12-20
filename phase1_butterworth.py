import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from config import W_P, W_S, DELTA_P, DELTA_S, TS
from filter_design import design_butterworth
from filter_design.utils import (
    compute_frequency_response, check_specs, frequency_grid, band_values,
    tolerance_db, magnitude_db
)
from filter_design.plotting import draw_limits, save_figure


def find_fir(window, cutoff, first_order):
    w = np.unique(np.append(frequency_grid(), [W_P, W_S, 1.0]))

    for order in range(first_order, 201):
        if window == "Hamming":
            b = signal.firwin(order + 1, cutoff, window="hamming")
        else:
            if order % 2:
                continue  # firls requires an odd number of taps
            b = signal.firls(order + 1, [0, W_P, W_S, 1], [1, 1, 0, 0], fs=2)

        _, H = signal.freqz(b, worN=w * np.pi)
        min_pass, max_pass, max_stop = band_values(H, w, W_P, W_S)
        if (min_pass >= 1 - DELTA_P - 1e-8
                and max_pass <= 1 + DELTA_P + 1e-8
                and max_stop <= DELTA_S + 1e-8):
            return order, H, w

    raise RuntimeError("No matching FIR found up to order 200")


def main():
    butterworth = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
    H, w = compute_frequency_response(butterworth)
    M = len(butterworth[1])
    ok, min_pass, max_pass, max_stop = check_specs(
        butterworth, W_P, W_S, DELTA_P, DELTA_S
    )

    Rp, Rs = tolerance_db(DELTA_P, DELTA_S)
    M_ref, cutoff = signal.buttord(W_P, W_S, Rp, Rs)
    reference = signal.butter(M_ref, cutoff, output="zpk")
    H_ref, _ = compute_frequency_response(reference, w)

    print("Phase 1a: Butterworth")
    print("Order:", M)
    print("Specifications satisfied:", ok)
    print(f"Passband: {min_pass:.6f} to {max_pass:.6f}")
    print(f"Stopband maximum: {max_stop:.6f}")
    print(f"Maximum difference vs SciPy: {np.max(np.abs(H - H_ref)):.3e}")

    pseudo = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS, scale=1)
    H_pseudo, _ = compute_frequency_response(pseudo, w)
    print(f"\nPhase 1b: pseudo-Tustin difference: {np.max(np.abs(H - H_pseudo)):.3e}")

    print("\nPhase 1c: sampling-period sensitivity")
    for factor in [0.1, 0.25, 0.5, 0.75, 1.25, 1.75, 2.25, 3.0]:
        trial = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, factor * TS)
        H_trial, _ = compute_frequency_response(trial, w)
        print(f"Ts x {factor:4.2f}: order {len(trial[1])}, "
              f"max error {np.max(np.abs(H - H_trial)):.3e}")

    print("\nPhase 1d: tolerance sensitivity (rows: passband, columns: stopband)")
    factors = [0.5, 1.0, 1.5, 2.0]
    orders = []

    for pass_factor in factors:
        row = []
        for stop_factor in factors:
            trial = design_butterworth(
                W_P, W_S, pass_factor * DELTA_P, stop_factor * DELTA_S, TS
            )
            row.append(len(trial[1]))
        orders.append(row)
        print(row)

    print("\nPhase 1e: comparison with FIR")
    M_hamming, H_hamming, w_hamming = find_fir("Hamming", cutoff, M)
    M_lsq, H_lsq, w_lsq = find_fir("Least squares", cutoff, M)
    print("Butterworth order:", M)
    print("Hamming FIR order:", M_hamming)
    print("Least-squares FIR order:", M_lsq)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.plot(w, magnitude_db(H), label=f"Manual (M={M})")
    ax.plot(w, magnitude_db(H_ref), "--", label=f"SciPy (M={M_ref})")
    draw_limits(ax, W_P, W_S, DELTA_P, DELTA_S)
    ax.set(title="Butterworth magnitude", ylim=(-80, 5), xlim=(0, 1))
    ax.legend()

    ax = axes[0, 1]
    ax.plot(w, np.unwrap(np.angle(H)))
    ax.set(title="Butterworth phase", ylabel="Phase (rad)", xlim=(0, 1))

    ax = axes[1, 0]
    ax.plot(w, magnitude_db(H), label=f"IIR M={M}")
    ax.plot(w_hamming, magnitude_db(H_hamming), label=f"Hamming M={M_hamming}")
    ax.plot(w_lsq, magnitude_db(H_lsq), label=f"Least squares M={M_lsq}")
    draw_limits(ax, W_P, W_S, DELTA_P, DELTA_S)
    ax.set(title="IIR vs FIR", ylim=(-80, 5), xlim=(0, 1))
    ax.legend()

    ax = axes[1, 1]
    image = ax.imshow(orders, cmap="Blues", vmin=0)
    ax.set(title="Order sensitivity", xlabel="Stopband tolerance factor",
           ylabel="Passband tolerance factor", xticks=range(4), yticks=range(4),
           xticklabels=factors, yticklabels=factors)
    for i in range(4):
        for j in range(4):
            color = "white" if orders[i][j] >= 12 else "black"
            ax.text(j, i, str(orders[i][j]), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, label="Order")

    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set_xlabel("Normalized frequency (×π rad/sample)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Magnitude (dB)")
    axes[1, 0].set_ylabel("Magnitude (dB)")

    save_figure(fig, "phase1_butterworth.png")


if __name__ == "__main__":
    main()
