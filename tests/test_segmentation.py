import unittest

import numpy as np
from PIL import Image

from solocrop.segmentation import render_cutout, select_mask
from solocrop.vision import Skip


class SegmentationTests(unittest.TestCase):
    def test_face_center_selects_the_correct_scaled_mask(self):
        masks = np.zeros((2, 4, 4), dtype=bool)
        masks[0, 0:2, 0:2] = True
        masks[1, 0:2, 2:4] = True
        selected = select_mask(masks, (11, 0, 19, 10), (20, 20))
        np.testing.assert_array_equal(selected, masks[1])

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
        np.testing.assert_array_equal(selected, masks[0])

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
