import unittest
from pathlib import Path
import numpy as np
from scipy import signal

from config import W_P, W_S, DELTA_P, DELTA_S, TS
from config import W_P_CONTEST, W_S_CONTEST, DELTA_P_CONTEST, DELTA_S_CONTEST
from filter_design import (
    design_butterworth, design_butterworth_with_gain,
    design_chebyshev1, design_chebyshev2, design_cauer
)
from filter_design.utils import (
    prewarping, compute_frequency_response, check_specs, tolerance_db
)
from filter_design.cost_function import rank_filters, compute_J
from phase3_design_contest import contest_filters
from phase1_butterworth import find_fir


class FilterTests(unittest.TestCase):

    def test_prewarping(self):
        self.assertAlmostEqual(prewarping(0.5, 2), 1.0)

    def test_butterworth_order_and_response(self):
        actual = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
        Rp, Rs = tolerance_db(DELTA_P, DELTA_S)
        order, cutoff = signal.buttord(W_P, W_S, Rp, Rs)
        expected = signal.butter(order, cutoff, output="zpk")

        self.assertEqual(len(actual[1]), 12)
        self.assertEqual(len(actual[1]), order)
        H_actual, _ = compute_frequency_response(actual)
        H_expected, _ = compute_frequency_response(expected)
        np.testing.assert_allclose(H_actual, H_expected, atol=1e-10, rtol=0)

    def test_butterworth_specs(self):
        filt = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
        ok, _, _, _ = check_specs(filt, W_P, W_S, DELTA_P, DELTA_S)
        self.assertTrue(ok)

    def test_butterworth_dc_gain(self):
        filt = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
        H, _ = compute_frequency_response(filt, np.array([0.0]))
        self.assertAlmostEqual(abs(H[0]), 1.0, places=12)

    def test_tustin_invariance(self):
        standard = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
        pseudo = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS, scale=1)
        H, _ = compute_frequency_response(standard)
        H_pseudo, _ = compute_frequency_response(pseudo)
        np.testing.assert_allclose(H, H_pseudo, atol=1e-10, rtol=0)

    def test_sampling_period_invariance(self):
        ref = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS)
        H_ref, _ = compute_frequency_response(ref)
        for factor in [0.1, 0.25, 0.5, 0.75, 1.25, 1.75, 2.25, 3]:
            filt = design_butterworth(W_P, W_S, DELTA_P, DELTA_S, TS * factor)
            H, _ = compute_frequency_response(filt)
            self.assertEqual(len(filt[1]), len(ref[1]))
            np.testing.assert_allclose(H, H_ref, atol=1e-10, rtol=0)

    def test_phase2_orders_and_specs(self):
        delta_s = 2 * DELTA_P
        functions = [design_butterworth, design_chebyshev1, design_chebyshev2, design_cauer]
        orders = [9, 5, 5, 3]

        for designer, expected_order in zip(functions, orders):
            with self.subTest(filter=designer.__name__):
                filt = designer(W_P, W_S, DELTA_P, delta_s, TS)
                self.assertEqual(len(filt[1]), expected_order)
                self.assertTrue(check_specs(filt, W_P, W_S, DELTA_P, delta_s)[0])

    def test_fir_comparison(self):
        Rp, Rs = tolerance_db(DELTA_P, DELTA_S)
        order, cutoff = signal.buttord(W_P, W_S, Rp, Rs)
        self.assertEqual(find_fir("Hamming", cutoff, order)[0], 90)
        self.assertEqual(find_fir("Least squares", cutoff, order)[0], 30)

    def test_contest_specs_and_stability(self):
        for name, filt in contest_filters().items():
            with self.subTest(filter=name):
                self.assertTrue(np.all(np.abs(filt[1]) < 1))
                self.assertTrue(check_specs(filt, W_P_CONTEST, W_S_CONTEST,
                                            DELTA_P_CONTEST, DELTA_S_CONTEST)[0])

    def test_contest_ranking(self):
        ranking = rank_filters(contest_filters(), W_P_CONTEST, W_S_CONTEST)
        self.assertEqual([row["name"] for row in ranking],
                         ["Cheby2", "Cauer", "Butterworth", "Cheby1"])
        self.assertEqual([row["M"] for row in ranking], [14, 6, 54, 14])
        self.assertAlmostEqual(ranking[0]["J"], 332.18, places=2)

    def test_original_matlab_responses(self):
        path = Path(__file__).resolve().parent / "reference" / "matlab_phase3.npz"
        filters = contest_filters()

        with np.load(path) as reference:
            self.assertAlmostEqual(reference["omega_p"].item() / np.pi, W_P_CONTEST)
            for i, name in enumerate(reference["names"]):
                with self.subTest(filter=name):
                    filt = filters[name]
                    H, _ = compute_frequency_response(filt)
                    self.assertEqual(len(filt[1]), reference["orders"][i])
                    tolerance = 0.002 if name == "Butterworth" else 1e-8
                    np.testing.assert_allclose(H, reference["responses"][i],
                                               atol=tolerance, rtol=0)

    def test_phase4_gain_and_specs(self):
        filt = design_butterworth_with_gain(W_P, W_S, DELTA_P, DELTA_S, TS)
        H, _ = compute_frequency_response(filt, np.array([0.0]))
        self.assertEqual(len(filt[1]), 12)
        self.assertAlmostEqual(abs(H[0]), 1 + DELTA_P, places=12)
        self.assertTrue(check_specs(filt, W_P, W_S, DELTA_P, DELTA_S, pass_min=1)[0])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            design_butterworth(0.8, 0.5, 0.1, 0.1, TS)
        with self.assertRaises(ValueError):
            design_butterworth(W_P, W_S, DELTA_P, DELTA_S, float("nan"))

    def test_unstable_filter_not_ranked(self):
        with self.assertRaises(ValueError):
            compute_J((np.array([-1]), np.array([1.1]), 1.0),
                      W_P_CONTEST, W_S_CONTEST)


if __name__ == "__main__":
    unittest.main()
