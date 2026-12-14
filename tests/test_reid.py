import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image

from solocrop.reid import (
    AppearanceMatcher, AppearanceReference, appearance_matte, clear_match, contradicts_face, face_mask_match,
    find_patch, masked_appearance, overlapping_proposals, patch_match, whole_face_proposal,
    select_body, texture_agrees, texture_features,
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

    def test_preview_only_filters_and_full_resolution_still_decides(self):
        photo = np.random.default_rng(20).integers(0, 256, (332, 464, 3), dtype=np.uint8)
        patch = photo[39:149, 73:159].copy()
        preview = cv2.resize(photo, (116, 83), interpolation=cv2.INTER_AREA)
        self.assertEqual(find_patch(photo, patch, preview), (73, 39, 159, 149))
        photo[157:267, 255:341] = patch
        self.assertIsNone(find_patch(photo, patch, preview))
        self.assertIsNone(find_patch(photo, np.full_like(patch, 20), preview))

    def test_tiny_reference_only_proves_a_pixel_exact_match(self):
        photo = np.random.default_rng(41).integers(0, 256, (50, 60, 3), dtype=np.uint8)
        small = Image.fromarray(photo[12:22, 4:13]).resize((18, 20), Image.Resampling.BICUBIC)
        matcher = AppearanceMatcher.__new__(AppearanceMatcher)
        ref = matcher.reference(small, None, None)
        self.assertIsNone(ref.body)
        self.assertFalse(ref.face)
        self.assertEqual(find_patch(photo, ref.patch), (4, 12, 13, 22))
        changed = ref.patch.copy()
        changed[5, 6] ^= 1
        self.assertIsNone(find_patch(photo, changed))
        photo[31:41, 30:39] = photo[12:22, 4:13]
        self.assertIsNone(find_patch(photo, ref.patch))

    def test_patch_tie_requires_distinct_edges(self):
        photo = np.random.default_rng(42).integers(0, 256, (68, 92, 3), dtype=np.uint8)
        crop = photo[8:32, 24:54]
        masks = np.zeros((2, 68, 92), dtype=np.float32)
        masks[:, 8:32, 29:49] = 1
        masks[0, 32:62, 24:54] = 1
        masks[1, 32:62, 30:48] = 1
        self.assertEqual(patch_match(photo, crop, masks), 0)
        masks[1] = masks[0]
        self.assertIsNone(patch_match(photo, crop, masks))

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

    def test_clothing_layout_separates_swapped_colors(self):
        pixels = np.full((60, 30, 3), 255, dtype=np.uint8)
        pixels[30:] = 0
        mask = np.ones(pixels.shape[:2], dtype=np.float32)
        box = (0, 0, 30, 60)
        _, a = masked_appearance(Image.fromarray(pixels), box, mask)
        _, b = masked_appearance(Image.fromarray(pixels[::-1]), box, mask)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertLess((a[1:] * b[1:]).sum() / 3, 0.5)

    def test_small_distant_figures_require_stronger_embeddings(self):
        scores = np.array([[0.68]])
        colors = np.full((1, 1, 4), 0.96)
        self.assertIsNone(select_body(scores, scores, colors, [625]))
        self.assertEqual(select_body(scores, scores, colors, [6400]), 0)

    def test_body_portraits_respect_face_detail_and_the_requested_limit(self):
        matcher = AppearanceMatcher.__new__(AppearanceMatcher)
        detector = Mock()
        detector.locate.return_value = ([(10, 5, 30, 25)], 0)
        scene = Image.new("RGB", (64, 80))
        masks = np.ones((1, 80, 64), np.float32)
        predictions = ([(0, 0, 64, 80)], masks)

        def portrait(size):
            return AppearanceReference((np.zeros(128),), np.ones((2, 512)), None, False, None, size)

        for sizes, threshold, expected in [([64], 0.52, 0.43), ([44, 44], 0.52, 0.43),
                                           ([64, 72], 0.52, 0.48), ([158], 0.52, 0.48),
                                           ([158], 0.36, 0.36)]:
            with self.subTest(sizes=sizes, threshold=threshold):
                refs = [portrait(size) for size in sizes]
                matcher.locate(scene, detector, refs, threshold, predictions)
                self.assertEqual(detector.locate.call_args.args[2], expected)

        detector.reset_mock()
        matcher.match_bodies = Mock(return_value=0)
        result = matcher.locate(scene, detector, [portrait(22)], 0.52, predictions)
        detector.locate.assert_not_called()
        self.assertEqual(result, (0, None, None))

    def test_equal_palettes_need_corroboration_from_two_photos(self):
        scores = np.array([[0.79, 0.77], [0.75, 0.78]])
        colors = np.full((2, 2, 4), 0.90)
        colors[:, :, 0] = 0.95
        # An equally strong rival should keep the result ambiguous.
        self.assertIsNone(select_body(scores, scores, colors, [6400, 6400]))
        colors[1, :, 1:] = 0.75
        colors[1, 1, 1:] = 0.85
        self.assertEqual(select_body(scores, scores, colors, [6400, 6400]), 0)

    def test_weak_match_cannot_rely_on_a_palette_with_the_wrong_layout(self):
        scores = np.array([[0.61, 0.57]])
        colors = np.full((1, 2, 4), 0.54)
        colors[:, :, 0] = 0.86
        self.assertIsNone(select_body(scores, scores, colors, [6400]))

    def test_body_texture_requires_consistent_geometry(self):
        points = np.array([(x*30, y*40) for x in range(4) for y in range(4)], np.float32)
        features = np.eye(len(points), dtype=np.float32)
        aligned = points[:, ::-1] * [-1, 1] + [180, 55]
        ref = (points, features)
        self.assertTrue(texture_agrees(ref, (aligned.astype(np.float32), features)))
        shuffled = np.random.default_rng(11).permutation(points)
        self.assertFalse(texture_agrees(ref, (shuffled, features)))
        self.assertFalse(texture_agrees(ref, (np.zeros_like(points), features)))
        self.assertIsNone(texture_features(Image.new("RGB", (90, 120), "grey")))
        self.assertFalse(texture_agrees(ref, None))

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
