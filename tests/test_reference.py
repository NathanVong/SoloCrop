import unittest
from unittest.mock import Mock

import numpy as np

from solocrop.vision import Detector, ReferenceSet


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


    def test_uses_two_distinct_reference_photos(self):
        # The mirrored embedding is part of the first photo, not another vote.
        primary = (np.array([0.0]), np.array([0.01]))
        backup = (np.array([0.20]),)
        reference = ReferenceSet((primary, backup))
        features = [np.array([0.60])]
        self.assertEqual(Detector.matching_faces(features, primary, 0.52), [])
        self.assertEqual(Detector.matching_faces(features, reference, 0.52), [0])

    def test_reference_photo_order_does_not_change_the_result(self):
        a, b = (np.array([0.0]),), (np.array([0.20]),)
        features = [np.array([0.10]), np.array([0.60])]
        actual = Detector.matching_faces(features, ReferenceSet((a, b)), 0.52)
        self.assertEqual(actual, Detector.matching_faces(features, ReferenceSet((b, a)), 0.52))


    def test_a_close_alternate_is_not_enough_for_a_marginal_match(self):
        photos = ((np.array([0.0]),), (np.array([0.037]),))
        self.assertEqual(Detector.matching_faces([np.array([0.545])], ReferenceSet(photos), 0.52), [])

    def test_strong_full_frame_match_precedes_small_patch_recovery(self):
        detector = Detector.__new__(Detector)
        detector.embeddings = Mock(return_value=([], []))
        faces = [(0, 0, 12, 12), (20, 0, 32, 12)]
        detector._yunet_embeddings = Mock(return_value=(faces, [np.array([0.16]), np.array([0.43])]))
        detector.recover_small_faces = Mock()
        self.assertEqual(detector.locate(None, (np.array([0.0]),), 0.52, []), (faces, 0))
        detector.recover_small_faces.assert_not_called()
