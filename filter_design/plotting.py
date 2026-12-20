from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .utils import compute_frequency_response, magnitude_db


PLOT_DIR = Path(__file__).resolve().parents[1] / "plots"


def draw_limits(ax, w_p, w_s, delta_p, delta_s, pass_min=None):
    lower = 1 - delta_p if pass_min is None else pass_min
    ax.axvline(w_p, color="gray", linestyle="--", linewidth=1)
    ax.axvline(w_s, color="gray", linestyle="--", linewidth=1)
    ax.axhline(magnitude_db(lower), color="green", linestyle=":", linewidth=1)
    ax.axhline(magnitude_db(1 + delta_p), color="green", linestyle=":", linewidth=1)
    ax.axhline(magnitude_db(delta_s), color="red", linestyle=":", linewidth=1)


def plot_responses(ax, filters, w_p, w_s, delta_p, delta_s):
    for name, filter_zpk in filters.items():
        H, w = compute_frequency_response(filter_zpk)
        ax.plot(w, magnitude_db(H), label=name)

    draw_limits(ax, w_p, w_s, delta_p, delta_s)
    ax.set(xlabel="Normalized frequency (×π rad/sample)", ylabel="Magnitude (dB)",
           xlim=(0, 1), ylim=(-80, 5))
    ax.grid(alpha=0.3)
    ax.legend()


def save_figure(fig, filename):
    PLOT_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
