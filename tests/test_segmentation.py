import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from solocrop.segmentation import Segmenter, refine_mask, render_cutout, select_mask
from solocrop.vision import Skip


class SegmentationTests(unittest.TestCase):
    def test_face_center_selects_the_correct_scaled_mask(self):
        masks = np.zeros((2, 4, 4), dtype=bool)
        masks[0, 0:2, 0:2] = True
        masks[1, 0:2, 2:4] = True
        selected = select_mask(masks, (11, 0, 19, 10), (20, 20))
        self.assertEqual(selected, 1)

    def test_overlapping_or_missing_face_masks_are_skipped(self):
        masks = np.ones((2, 4, 4), dtype=bool)
        with self.assertRaises(Skip):
            select_mask(masks, (0, 0, 4, 4), (4, 4))
        masks[:] = False
        with self.assertRaises(Skip):
            select_mask(masks, (0, 0, 4, 4), (4, 4))

    def test_overlapping_proposals_can_be_resolved_using_a_bystander(self):
        masks = np.zeros((3, 12, 12), dtype=bool)
        masks[0, 1:11, 1:5] = True  # Target
        masks[1, 1:11, 7:11] = True  # Bystander
        masks[2] = masks[0]
        masks[2, 4:11, 5:9] = True  # Includes the bystander's arm
        target = (1, 1, 5, 5)
        bystanders = [(7, 1, 11, 5)]

        with self.assertRaises(Skip):
            select_mask(masks, target, (12, 12))
        selected = select_mask(masks, target, (12, 12), bystanders=bystanders)
        self.assertEqual(selected, 0)

        masks[0, 5:] = False  # No credible full-body alternative
        with self.assertRaises(Skip):
            select_mask(masks, target, (12, 12), bystanders=bystanders)

    def test_cutout_clears_hidden_background_pixels(self):
        image = Image.new("RGB", (5, 5), (219, 64, 41))
        matte = Image.new("L", (5, 5))
        matte.putpixel((2, 2), 255)
        cutout = render_cutout(image, matte, padding=0.04)
        self.assertEqual(cutout.size, (3, 3))
        self.assertEqual(cutout.getpixel((1, 1)), (219, 64, 41, 255))
        self.assertEqual(cutout.getpixel((0, 0)), (0, 0, 0, 0))

    def test_overlapping_face_centres_use_the_rest_of_the_face(self):
        masks = np.zeros((2, 16, 16), dtype=bool)
        masks[0, 1:15, 1:12] = True
        masks[1, 2:14, 7:15] = True
        self.assertEqual(select_mask(masks, (2, 2, 12, 12), (16, 16)), 0)

    def test_border_expansion_stays_connected_and_avoids_other_people(self):
        probabilities = np.zeros((2, 9, 9), dtype=float)
        probabilities[0, 2:6, 2:5] = 0.8
        probabilities[0, 6, 2:5] = 0.4
        probabilities[0, 5, 5] = 0.4
        probabilities[1, 5, 5] = 0.45
        probabilities[0, 0, 0] = 0.4
        expected = np.zeros((9, 9), dtype=bool)
        expected[2:7, 2:5] = True
        np.testing.assert_array_equal(refine_mask(probabilities, 0), expected)

    def test_group_crop_preserves_background_and_masks_neighbour(self):
        scene = Image.new("RGB", (20, 16))
        masks = np.zeros((2, 16, 20), dtype=np.float32)
        masks[0, 2:14, 3:9] = 1
        masks[1, 3:12, 9:15] = 1
        faces = [(4, 3, 7, 6), (10, 3, 13, 6)]
        detector = Mock()
        detector.locate.return_value = (faces, 0)
        detector.body_boxes.return_value = []
        engine = Segmenter.__new__(Segmenter)
        frame, alpha = engine.group_frame(scene, detector, None, 0.52, 0.3, ([], masks))
        self.assertEqual(frame, (1, 0, 11, 16))
        self.assertEqual(alpha.getpixel((4, 4)), 255)  # Target
        self.assertEqual(alpha.getpixel((2, 1)), 255)  # Background
        self.assertEqual(alpha.getpixel((9, 9)), 0)    # Bystander's torso
