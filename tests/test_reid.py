import unittest

import cv2
import numpy as np

from solocrop.reid import clear_match, face_mask_match, find_patch, patch_match


class AppearanceTests(unittest.TestCase):
    def test_similarity_requires_a_clear_lead(self):
        self.assertEqual(clear_match([0.80, 0.64], 0.78, 0.07), 0)
        self.assertIsNone(clear_match([0.80, 0.76], 0.78, 0.07))
        self.assertIsNone(clear_match([0.74], 0.78, 0.07))

    def test_same_image_patch_maps_to_a_person_mask(self):
        rng = np.random.default_rng(18)
        photo = rng.integers(0, 256, (72, 92, 3), dtype=np.uint8)
        patch = cv2.resize(photo[8:40, 12:42], (60, 64), interpolation=cv2.INTER_CUBIC)
        masks = np.zeros((2, 72, 92), dtype=np.float32)
        masks[0, 8:60, 12:42] = 1
        masks[1, 10:60, 52:85] = 1
        self.assertEqual(find_patch(photo, patch), (12, 8, 42, 40))
        self.assertEqual(patch_match(photo, patch, masks), 0)

    def test_repeated_patch_is_ambiguous(self):
        rng = np.random.default_rng(19)
        patch = rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)
        photo = np.zeros((80, 92, 3), dtype=np.uint8)
        photo[5:35, 10:40] = patch
        photo[40:70, 50:80] = patch
        self.assertIsNone(find_patch(photo, patch))

    def test_only_a_clear_mask_can_resolve_an_overlapping_face(self):
        masks = np.zeros((2, 24, 24), dtype=np.float32)
        masks[0, 3:10, 4:11] = 0.98
        masks[1, 3:10, 4:11] = 0.65
        self.assertEqual(face_mask_match(masks, (4, 3, 11, 10), (24, 24)), 0)
        masks[1, 3:10, 4:11] = 0.90
        self.assertIsNone(face_mask_match(masks, (4, 3, 11, 10), (24, 24)))
