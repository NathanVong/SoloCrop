import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from solocrop.segmentation import Segmenter, refine_mask, render_cutout, select_mask, separate_luggage
from solocrop.vision import Skip


class SegmentationTests(unittest.TestCase):
    def test_contrast_pass_must_improve_separation_and_preserve_both_people(self):
        scene = Image.new("RGB", (100, 120), (32, 32, 32))
        scene.paste((224, 224, 224), (30, 10, 50, 100))
        masks = np.zeros((2, 120, 100), dtype=np.float32)
        masks[0, 10:100, 10:34] = 1
        masks[1, 10:100, 34:50] = 1
        clearer = masks.copy()
        clearer[0, :, 30:34] = 0
        clearer[1, 10:100, 30:34] = 1
        engine = Segmenter.__new__(Segmenter)
        engine.predict = Mock(return_value=([], clearer[::-1]))
        for i in (0, 1):
            np.testing.assert_array_equal(engine.refine_boundary(scene, masks, i), clearer)
        self.assertEqual(masks[0, 20, 32], 1)
        for failed in (masks[::-1], clearer[:1], np.concatenate((clearer, clearer[:1]))):
            engine.predict.return_value = [], failed
            self.assertIs(engine.refine_boundary(scene, masks, 0), masks)
        engine.predict.reset_mock()
        self.assertIs(engine.refine_boundary(Image.new("RGB", scene.size), masks, 0), masks)
        engine.predict.assert_not_called()

    def test_clothing_below_an_obstruction_needs_colour_and_pose_agreement(self):
        scene = Image.new("RGB", (100, 120), (80, 80, 80))
        scene.paste((200, 30, 45), (32, 10, 56, 70))
        scene.paste((200, 30, 45), (40, 82, 56, 92))
        masks = np.zeros((2, 120, 100), dtype=np.float32)
        masks[0, 10:70, 32:56] = 0.98
        masks[1, 60:119, 50:80] = 0.95
        face = (35, 12, 49, 26)
        joined = masks.copy()
        joined[0, 82:92, 40:56] = 0.99
        engine = Segmenter.__new__(Segmenter)
        engine.predict = Mock(return_value=([], joined[:, ::-1, ::-1]))
        recovered = engine.extend_occluded(scene, masks, 0, face)
        self.assertGreater(recovered[0, 85, 42], 0.5)
        self.assertEqual(recovered[0, 75, 42], 0)
        self.assertEqual(masks[0, 85, 42], 0)
        engine.predict.return_value = [], masks[:, ::-1, ::-1]
        self.assertIsNone(engine.extend_occluded(scene, masks, 0, face))
        engine.predict.reset_mock()
        self.assertIsNone(engine.extend_occluded(Image.new("RGB", scene.size), masks, 0, face))
        engine.predict.assert_not_called()

    def test_luggage_suppression_only_trims_protruding_objects(self):
        person = np.zeros((1, 40, 48), np.float32)
        person[0, 2:38, 4:28] = 0.98
        bags = np.zeros((3, 40, 48), np.float32)
        bags[0, 15:25, 25:40] = 0.95  # Overlaps one edge.
        bags[1, 10:25, 10:20] = 0.95  # Fully contained, possibly clothing.
        result = separate_luggage(person.copy(), bags)
        self.assertEqual(result[0, 20, 26], 0)
        np.testing.assert_array_equal(result[:, :, :22], person[:, :, :22])
        large = np.zeros_like(person)
        large[0, 2:38, 16:48] = 1  # Would delete half of the torso.
        np.testing.assert_array_equal(separate_luggage(person.copy(), large), person)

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

    def test_group_crop_uses_the_matched_face_to_restore_missing_legs(self):
        scene = Image.new("RGB", (100, 120))
        masks = np.zeros((2, 120, 100), dtype=np.float32)
        masks[0, 10:50, 10:40] = 1
        masks[1, 10:90, 60:90] = 1
        detector = Mock()
        detector.locate.return_value = ([(18, 12, 32, 26), (68, 12, 82, 26)], 0)
        detector.body_boxes.return_value = [(10, 10, 40, 110), (60, 10, 90, 90)]
        engine = Segmenter.__new__(Segmenter)
        frame, alpha = engine.group_frame(scene, detector, None, 0.52, 0, ([], masks))
        self.assertEqual(frame, (10, 10, 40, 110))
        self.assertEqual(alpha.getpixel((75, 20)), 0)

    def test_mirror_recovery_keeps_coordinates_and_all_people(self):
        scene = Image.new("RGB", (60, 40))
        masks = np.zeros((2, 20, 30), dtype=np.float32)
        masks[0, 2:18, 2:14] = 1
        masks[1, 2:18, 10:20] = 1
        clearer = masks.copy()
        clearer[0, :, 12:] = 0
        clearer[1, :, :12] = 0
        boxes = np.array([[20, 4, 36, 36], [36, 4, 56, 36]])
        alternate = clearer[::-1, :, ::-1]
        engine = Segmenter.__new__(Segmenter)
        engine.predict = Mock(return_value=(boxes, alternate))
        result, people = engine.resolve_overlaps(scene, (None, masks))
        np.testing.assert_array_equal(result, [[24, 4, 40, 36], [4, 4, 24, 36]])
        np.testing.assert_array_equal(people, clearer[::-1])
        engine.predict.return_value = (boxes[:1], alternate[:1])
        original = (None, masks)
        self.assertIs(engine.resolve_overlaps(scene, original), original)
        engine.predict.reset_mock()
        engine.resolve_overlaps(scene, (boxes, clearer))
        engine.predict.assert_not_called()

    def test_horizontal_recovery_requires_unique_agreement(self):
        scene = Image.new("RGB", (60, 40))
        core = np.zeros((40, 60), dtype=np.float32)
        core[15:30, 5:47] = 1
        whole = core.copy()
        whole[8:15, 40:47] = 1
        engine = Segmenter.__new__(Segmenter)
        engine.predict = Mock(return_value=(None, whole[None, ::-1, ::-1]))
        np.testing.assert_array_equal(engine.refine_pose(scene, core), whole)
        engine.predict.return_value = (None, np.stack([core, whole])[:, ::-1, ::-1])
        self.assertIsNone(engine.refine_pose(scene, core))
        engine.predict.reset_mock()
        self.assertIsNone(engine.refine_pose(scene, core.T))
        engine.predict.assert_not_called()
