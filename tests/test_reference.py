import unittest

import numpy as np

from solocrop.vision import Detector


class ReferenceTests(unittest.TestCase):
    def test_mirror_fallback_only_after_original_misses(self):
        ref = (np.array([0.0]), np.array([0.3]))
        self.assertEqual(Detector.matching_faces([np.array([0.7])], ref, 0.52), [0])
        self.assertEqual(Detector.matching_faces([np.array([0.1]), np.array([0.7])], ref, 0.52), [0])

    def test_original_ambiguity_survives_fallback(self):
        ref = (np.array([0.0]), np.array([0.3]))
        self.assertEqual(Detector.matching_faces([np.array([-0.11]), np.array([0.1])], ref, 0.52), [0, 1])

    def test_clear_distance_margin_resolves_crowded_frame(self):
        ref = (np.array([0.0]),)
        self.assertEqual(Detector.matching_faces([np.array([0.32]), np.array([0.48])], ref, 0.52), [0])
