import unittest
from importlib.util import find_spec

import numpy as np

from vocal_decoder.dark_filter import HOP, correct_dark


@unittest.skipUnless(find_spec("scipy"), "The filter extra supplies SciPy")
class DarkFilterTests(unittest.TestCase):
    def test_constant_masks_preserve_stereo_through_a_partial_final_window(self):
        random = np.random.default_rng(203)
        x = random.normal(0, .05, (65 * HOP + 13, 2)).astype("float32")
        h = random.normal(0, .08, x.shape).astype("float32")
        full = correct_dark(x, h, mode="full")
        for fraction, stem in [(0., np.zeros_like(x)), (.5, .5 * x), (1., x)]:
            expected = h.astype("float64") + fraction * (full.astype("float64") - h)
            for mode in ("vocal", "uniform"):
                wave = correct_dark(x, h, stem, mode=mode)
                self.assertEqual(wave.shape, x.shape)
                self.assertEqual(wave.dtype, np.float32)
                np.testing.assert_allclose(wave, expected, rtol=0, atol=2e-7)
            complement = correct_dark(x, h, stem, mode="remainder")
            np.testing.assert_allclose(complement + expected, h.astype("float64") + full, rtol=0, atol=2e-7)

    def test_single_sample_silence_and_peak_limiting(self):
        silent = np.zeros((1, 2))
        for mode in ("vocal", "uniform", "full", "remainder"):
            np.testing.assert_array_equal(correct_dark(silent, silent, silent, mode=mode), silent)
        x = np.tile([[4., -3.], [-2., 3.]], (13, 1))
        for mode in ("vocal", "uniform", "full", "remainder"):
            self.assertLessEqual(np.abs(correct_dark(x, x[::-1], x, mode=mode)).max(), 1.)

    def test_input_alignment_and_finite_audio(self):
        x = np.zeros((20, 2))
        with self.assertRaises(ValueError):
            correct_dark(x, x, x[:-1])
        with self.assertRaises(ValueError):
            correct_dark(x, x + np.nan, mode="full")
