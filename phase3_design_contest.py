import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from config import W_P_CONTEST as W_P, W_S_CONTEST as W_S
from config import DELTA_P_CONTEST as DELTA_P, DELTA_S_CONTEST as DELTA_S, TS
from filter_design import design_butterworth, design_chebyshev1, design_chebyshev2, design_cauer
from filter_design.cost_function import rank_filters
from filter_design.utils import compute_frequency_response, check_specs, magnitude_db
from filter_design.plotting import PLOT_DIR, draw_limits, save_figure


def contest_filters():
    args = (W_P, W_S, DELTA_P, DELTA_S, TS)
    return {
        "Butterworth": design_butterworth(*args),
        "Cheby1": design_chebyshev1(*args),
        "Cheby2": design_chebyshev2(*args),
        "Cauer": design_cauer(*args)
    }


def main():
    filters = contest_filters()
    ranking = rank_filters(filters, W_P, W_S)
    reference_path = Path(__file__).resolve().parent / "reference" / "matlab_phase3.npz"
    reference = np.load(reference_path)

    print("Phase 3: design contest")
    print(f"{'Filter':<14} {'M':>4} {'J_ord':>8} {'J_freq':>8} {'J_phase':>8} "
          f"{'J_stab':>8} {'J_trans':>8} {'J':>9} {'Specs':>6}")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for col, result in enumerate(ranking):
        name = result["name"]
        H, w = compute_frequency_response(filters[name])
        ok, min_pass, max_pass, max_stop = check_specs(filters[name], W_P, W_S, DELTA_P, DELTA_S)
        result["specs_satisfied"] = bool(ok)
        result["min_pass"] = float(min_pass)
        result["max_pass"] = float(max_pass)
        result["max_stop"] = float(max_stop)

        ref_index = list(reference["names"]).index(name)
        H_matlab = reference["responses"][ref_index]
        result["matlab_max_response_error"] = float(np.max(np.abs(H - H_matlab)))

        print(f"{name:<14} {result['M']:>4} {result['J_order']:>8.1f} "
              f"{result['J_freq']:>8.1f} {result['J_phase']:>8.1f} "
              f"{result['J_stab']:>8.1f} {result['J_trans']:>8.1f} "
              f"{result['J']:>9.2f} {str(ok):>6}")

        ax = axes[0, col]
        ax.plot(w, magnitude_db(H))
        draw_limits(ax, W_P, W_S, DELTA_P, DELTA_S)
        ax.set(title=f"{col + 1}. {name}\nM={result['M']}, J={result['J']:.2f}",
               xlim=(0, 1), ylim=(-80, 5))
        ax.grid(alpha=0.3)

        ax = axes[1, col]
        ax.plot(w, np.unwrap(np.angle(H)))
        ax.axvline(W_P, color="gray", linestyle="--")
        ax.axvline(W_S, color="gray", linestyle="--")
        ax.set(xlim=(0, 1), xlabel="Normalized frequency")
        ax.grid(alpha=0.3)

    axes[0, 0].set_ylabel("Magnitude (dB)")
    axes[1, 0].set_ylabel("Phase (rad)")
    fig.suptitle("Design contest — frequency and phase response")
    save_figure(fig, "phase3_design_contest.png")

    print("\nMaximum complex-response errors vs original MATLAB data:")
    for result in ranking:
        print(f"{result['name']}: {result['matlab_max_response_error']:.3e}")

    with (PLOT_DIR / "phase3_results.json").open("w") as file:
        json.dump(ranking, file, indent=4)
    reference.close()


if __name__ == "__main__":
    main()
