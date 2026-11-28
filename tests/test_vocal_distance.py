import math
import unittest

import numpy as np

from vocal_decoder.compare import vocal_distance, vocal_distance_components


class VocalDistanceTests(unittest.TestCase):
    def test_gain_only_and_reversed_polarity(self):
        vocal = np.array([[1.0, -0.25], [-0.5, 0.75]])
        louder = vocal_distance_components(2 * vocal, vocal)
        self.assertAlmostEqual(louder.level_db, 20 * math.log10(2))
        self.assertAlmostEqual(louder.level_squared, vocal_distance(2 * vocal, vocal) ** 2)
        self.assertEqual(louder.shape_squared, 0)
        self.assertEqual(louder.unit_distance, 0)

        inverted = vocal_distance_components(-vocal, vocal)
        self.assertEqual(inverted.level_squared, 0)
        self.assertAlmostEqual(inverted.unit_distance, 2)
        self.assertAlmostEqual(inverted.shape_squared, vocal_distance(-vocal, vocal) ** 2)

    def test_stereo_channels_share_one_level(self):
        reference = np.array([[1.0, 0.5], [-0.5, 1.0]])
        candidate = reference * [0.25, 2.0]
        split = vocal_distance_components(candidate, reference)
        swapped = vocal_distance_components(reference, candidate)
        self.assertGreater(split.shape_squared, 0)
        self.assertGreater(split.level_squared, 0)
        self.assertAlmostEqual(split.level_db, -swapped.level_db)
        self.assertAlmostEqual(split.level_squared, swapped.level_squared)
        self.assertAlmostEqual(split.shape_squared, swapped.shape_squared)
        self.assertAlmostEqual(split.level_squared + split.shape_squared,
                               vocal_distance(candidate, reference) ** 2)

    def test_threshold_and_invalid_inputs(self):
        quiet = np.array([0.9e-5])
        audible = np.array([1.1e-5])
        self.assertIsNone(vocal_distance(quiet, quiet))
        self.assertIsNone(vocal_distance_components(quiet, quiet))
        self.assertGreater(vocal_distance(quiet, audible), 0)
        self.assertIsNone(vocal_distance_components(quiet, audible))
        self.assertEqual(vocal_distance_components(audible, audible).shape_squared, 0)
        for a, b in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])]:
            for measure in (vocal_distance, vocal_distance_components):
                with self.subTest(a=a, b=b, measure=measure.__name__), self.assertRaises(ValueError):
                    measure(a, b)
