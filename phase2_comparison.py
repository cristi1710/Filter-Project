import matplotlib.pyplot as plt

from config import W_P, W_S, DELTA_P, TS
from filter_design import design_butterworth, design_chebyshev1, design_chebyshev2, design_cauer
from filter_design.utils import check_specs
from filter_design.plotting import plot_responses, save_figure


def main():
    delta_s = 2 * DELTA_P
    args = (W_P, W_S, DELTA_P, delta_s, TS)

    butterworth = design_butterworth(*args)
    M = len(butterworth[1])
    filters = {
        "Butterworth": butterworth,
        "Chebyshev I": design_chebyshev1(*args),
        "Chebyshev II": design_chebyshev2(*args),
        "Cauer": design_cauer(*args),
        "Chebyshev I fixed": design_chebyshev1(*args, order=M),
        "Chebyshev II fixed": design_chebyshev2(*args, order=M),
    }
    ripple = {
        "Butterworth": (0, 0),
        "Chebyshev I": (1, 0),
        "Chebyshev II": (0, 1),
        "Cauer": (1, 1),
        "Chebyshev I fixed": (1, 0),
        "Chebyshev II fixed": (0, 1),
    }

    ranking = []
    for name in filters:
        order = len(filters[name][1])
        pass_ripple, stop_ripple = ripple[name]
        score = order + 1.2 * pass_ripple + 0.1 * stop_ripple
        ok, _, _, _ = check_specs(filters[name], W_P, W_S, DELTA_P, delta_s)
        ranking.append((score, name, order, ok))

    ranking.sort()
    print("Phase 2: filter comparison")
    print(f"{'Filter':<22} {'Order':>5} {'Score':>7} {'Specs':>6}")
    for score, name, order, ok in ranking:
        print(f"{name:<22} {order:>5} {score:>7.1f} {str(ok):>6}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    optimal_filters = {name: filters[name] for name in ("Butterworth", "Chebyshev I", "Chebyshev II", "Cauer")}
    plot_responses(axes[0], optimal_filters, W_P, W_S, DELTA_P, delta_s)
    axes[0].set_title("Minimum-order filters")

    fixed_filters = {name: filters[name] for name in ("Butterworth", "Chebyshev I fixed", "Chebyshev II fixed")}
    plot_responses(axes[1], fixed_filters, W_P, W_S, DELTA_P, delta_s)
    axes[1].set_title(f"Comparison at fixed order M={M}")
    save_figure(fig, "phase2_comparison.png")


if __name__ == "__main__":
    main()
