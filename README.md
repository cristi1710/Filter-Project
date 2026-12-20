# IIR Filter Design

Python version of my Digital Signal Processing university project, originally developed in MATLAB.

The goal was to design low-pass IIR filters from frequency-domain specifications and compare Butterworth, Chebyshev I, Chebyshev II and Cauer (elliptic) filters. The Butterworth design implements the bilinear-transform equations directly; the other filters use SciPy.

## Run

Install the dependencies and run the four experiments from the project directory:

```bash
python -m pip install -r requirements.txt
python phase1_butterworth.py
python phase2_comparison.py
python phase3_design_contest.py
python phase4_butterworth_gain.py
python -m unittest -v
```

Graphs are saved automatically in `plots/`. Tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

## Phase 1 — Butterworth and FIR comparison

The Butterworth filter uses prewarping, the minimum-order formula, analog pole placement and bilinear mapping. The experiment also compares Tustin and pseudo-Tustin, changes the sampling period, varies the two tolerances and searches for matching FIR filters.

| Design | Order |
|---|---:|
| Butterworth | 12 |
| Hamming-window FIR | 90 |
| Least-squares FIR | 30 |

The manual Butterworth frequency response agrees with the SciPy reference to about 4e-15 in the reference run. Sampling-period changes with fixed normalized band edges do not change the digital response beyond roundoff.

![Butterworth and FIR comparison](plots/phase1_butterworth.png)

## Phase 2 — Filter comparison

The stopband tolerance is doubled compared with Phase 1. The score is the filter order plus 1.2 for passband ripple and 0.1 for stopband ripple.

| Filter | Order | Score |
|---|---:|---:|
| Cauer | 3 | 4.3 |
| Chebyshev II | 5 | 5.1 |
| Chebyshev I | 5 | 6.2 |
| Butterworth | 9 | 9.0 |
| Chebyshev II (fixed order) | 9 | 9.1 |
| Chebyshev I (fixed order) | 9 | 10.2 |

Cauer has the lowest score. Chebyshev II is an alternative with a monotonic passband and relatively low order.

![Filter comparison](plots/phase2_comparison.png)

## Phase 3 — Design contest

The passband tolerance is 5%, the minimum stopband attenuation is 35 dB, and the transition width is π/33 rad/sample. The exact passband frequency is taken from the saved MATLAB contest data.

I used a weighted criterion **J = J_order + J_freq + J_phase + J_stab + J_trans**, combining filter order, magnitude error, group-delay variation, maximum pole radius and transient overshoot. The weights are 2, 50, 20, 10 and 20, respectively.

| Rank | Filter | Order | J (Python) |
|---:|---|---:|---:|
| 1 | Chebyshev II | 14 | 332.18 |
| 2 | Cauer | 6 | 412.46 |
| 3 | Butterworth | 54 | 472.45 |
| 4 | Chebyshev I | 14 | 737.57 |

All four filters are stable and satisfy the sampled frequency-domain specifications, including the exact band edges. Chebyshev II has the lowest cost.

![Design contest](plots/phase3_design_contest.png)

The complete scores, band limits and MATLAB comparison errors are in [phase3_results.json](plots/phase3_results.json).

### MATLAB reference

`reference/matlab_phase3.npz` contains the original MATLAB responses (5,000 complex samples per filter), orders, names and passband frequency, converted from the original MAT file.

The Python version reproduces the original filter ranking and the Chebyshev II score of 332.18. Maximum complex-response differences are below 1e-8 for Chebyshev I, Chebyshev II and Cauer. The order-54 Butterworth differs by approximately 7.38e-4; it is evaluated in second-order sections (SOS), rather than as one high-order polynomial. Its original MATLAB score was 471.43, versus 472.45 in Python.

The Hamming FIR order changes from 89 to 90 because the Python check includes the exact passband edge, which the order-89 design fails. Phase 2 uses the minimum orders from SciPy's design functions; the original MATLAB report obtained order 9 for Chebyshev I with its iterative search, whereas the order-5 Python design satisfies the sampled specifications.

## Phase 4 — Prescribed DC gain

The Butterworth filter is redesigned with the original Phase 1 band limits and gain at DC equal to 1 + Δp. The resulting order is 12 and the measured DC gain is 1.07081081, matching the target.

![Butterworth with prescribed DC gain](plots/phase4_butterworth_gain.png)

## Implementation

- `config.py` — design specifications, with digital frequencies normalized to Nyquist.
- `filter_design/` — filter design, frequency response, stability checks and ranking. Filters use zeros, poles and gain (ZPK), converted to SOS for numerical evaluation.
- `phase1_butterworth.py` – `phase4_butterworth_gain.py` — experiments.
- `test_filters.py` — 14 automated tests, including comparison against SciPy and the saved MATLAB responses.

The Python design follows the Butterworth bilinear-transform method from the course's `But_FTI` function by Bogdan Dumitrescu and Dan Stefanoiu. The contest criterion and experiments are based on my original project.
