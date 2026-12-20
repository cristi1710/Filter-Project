import numpy as np

# All digital frequencies are normalized to Nyquist.
W_P = 1.1887107338 / np.pi
W_S = 1.4985168813 / np.pi
DELTA_P = 0.0708108108
DELTA_S = DELTA_P
TS = 2.1891891892

W_P_CONTEST = 1.6302318634844333 / np.pi
W_S_CONTEST = W_P_CONTEST + 1 / 33
DELTA_P_CONTEST = 0.05
DELTA_S_CONTEST = 10**(-35 / 20)
