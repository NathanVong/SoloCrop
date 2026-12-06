import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image

from solocrop.reid import (
    appearance_matte, clear_match, contradicts_face, face_mask_match,
    find_patch, masked_appearance, overlapping_proposals, patch_match, whole_face_proposal,
)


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

    def test_body_color_features_discard_background(self):
        first = np.zeros((20, 24, 3), dtype=np.uint8)
        second = np.full_like(first, 255)
        foreground = np.zeros(first.shape[:2], dtype=np.float32)
        foreground[3:16, 6:18] = 1
        first[foreground > 0] = (211, 70, 120)
        second[foreground > 0] = (211, 70, 120)
        crop1, colors1 = masked_appearance(Image.fromarray(first), (0, 0, 24, 20), foreground)
        crop2, colors2 = masked_appearance(Image.fromarray(second), (0, 0, 24, 20), foreground)
        np.testing.assert_array_equal(colors1, colors2)
        np.testing.assert_array_equal(np.asarray(crop1), np.asarray(crop2))

    def test_body_matte_removes_pixels_with_a_stronger_competing_mask(self):
        predictions = np.zeros((2, 20, 24), dtype=np.float32)
        predictions[0, 3:16, 6:18] = 0.95
        predictions[0, 6:13, 18:21] = 0.55
        predictions[1, 6:13, 18:21] = 0.96
        frame, matte = appearance_matte(Image.new("RGB", (24, 20)), predictions, 0, 0)
        self.assertEqual(frame, (6, 3, 18, 16))
        self.assertEqual(matte.getpixel((13, 9)), 255)
        self.assertEqual(matte.getpixel((19, 9)), 0)

    def test_a_clear_different_face_vetoes_body_evidence(self):
        detector = Mock()
        detector.reference_embeddings.return_value = ([(10, 10, 40, 40)], [np.array([0.8])])
        references = ((np.array([0.0]),),)
        photo = Image.new("RGB", (64, 64))
        masks = np.zeros((2, 64, 64), dtype=np.float32)
        masks[0, :50, :50] = 0.95
        self.assertTrue(contradicts_face(photo, detector, references, masks, 0))
        self.assertFalse(contradicts_face(photo, detector, references, masks, 1))

    def test_full_mask_wins_over_a_duplicate_torso(self):
        masks = np.zeros((3, 20, 24), dtype=np.float32)
        masks[0, 3:12, 5:12] = 0.95
        masks[1, 3:18, 5:13] = 0.95
        masks[2, 5:17, 17:23] = 0.95
        np.testing.assert_array_equal(overlapping_proposals(masks, 0), [True, True, False])
        self.assertEqual(whole_face_proposal(masks, (6, 4, 11, 9), (24, 20)), 1)

    def test_a_shared_face_does_not_merge_different_bodies(self):
        masks = np.zeros((2, 20, 24), dtype=np.float32)
        masks[0, 3:17, 2:11] = 0.95
        masks[1, 3:17, 8:18] = 0.95
        self.assertIsNone(whole_face_proposal(masks, (8, 3, 10, 9), (24, 20)))
