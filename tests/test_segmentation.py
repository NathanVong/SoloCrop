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

    def test_cutout_clears_hidden_background_pixels(self):
        image = Image.new("RGB", (5, 5), (219, 64, 41))
        matte = Image.new("L", (5, 5))
        matte.putpixel((2, 2), 255)
        cutout = render_cutout(image, matte, padding=0.04)
        self.assertEqual(cutout.size, (3, 3))
        self.assertEqual(cutout.getpixel((1, 1)), (219, 64, 41, 255))
        self.assertEqual(cutout.getpixel((0, 0)), (0, 0, 0, 0))
