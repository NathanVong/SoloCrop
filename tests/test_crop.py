import tempfile
import unittest
from pathlib import Path

from PIL import Image
from solocrop.cli import read_image, reference_paths, save_crop
from solocrop.vision import associated_body, crop_box, Skip


class CroppingTests(unittest.TestCase):
    def setUp(self):
        self.faces = [(35, 12, 47, 26), (67, 14, 80, 30)]
        self.people = [(20, 10, 60, 100), (65, 12, 90, 87)]

    def test_margin_yields_to_full_body_at_image_edge(self):
        self.assertEqual(crop_box((100, 100), self.faces, 0, self.people, .2), self.people[0])

    def test_second_person_can_be_selected(self):
        self.assertEqual(crop_box((100, 100), self.faces, 1, self.people, 0), self.people[1])

    def test_overlapping_bodies_with_separate_faces(self):
        box = crop_box((100, 100), self.faces, 0, [self.people[0], (58, 12, 90, 87)], 0)
        self.assertEqual(box, (20, 10, 60, 100))

    def test_unidentified_overlapping_body_can_be_excluded(self):
        bodies = [self.people[0], (58, 12, 90, 87)]
        self.assertEqual(crop_box((100, 100), self.faces[:1], 0, bodies, 0), (20, 10, 58, 100))

    def test_unidentified_body_requiring_a_large_trim_is_skipped(self):
        bodies = [self.people[0], (55, 12, 90, 87)]
        with self.assertRaises(Skip):
            crop_box((100, 100), self.faces[:1], 0, bodies, 0)

    def test_unidentified_body_covering_target_face_is_skipped(self):
        bodies = [self.people[0], (44, 18, 90, 87)]
        with self.assertRaises(Skip):
            crop_box((100, 100), self.faces[:1], 0, bodies, 0)

    def test_overlapping_boxes_require_mutual_preference(self):
        faces = [(44, 10, 56, 22), (76, 10, 88, 22)]
        bodies = [(20, 0, 80, 100), (45, 0, 115, 100)]
        self.assertEqual(associated_body(faces, 0, bodies), 0)
        with self.assertRaises(Skip):
            associated_body(faces, 0, [bodies[0], bodies[0]])

    def test_vertical_trim_can_preserve_standing_subject(self):
        faces = [(40, 10, 55, 25), (40, 88, 55, 99)]
        body = [(20, 0, 80, 100)]
        self.assertEqual(crop_box((100, 100), faces, 0, body, 0), (20, 0, 80, 88))
        faces[1] = (40, 50, 55, 65)
        with self.assertRaises(Skip):
            crop_box((100, 100), faces, 0, body, 0)

    def test_retry_can_exclude_a_neighbour_with_an_overlapping_face_box(self):
        faces = [(20, 12, 40, 32), (36, 22, 56, 42)]
        body = [(10, 0, 60, 100)]
        self.assertEqual(crop_box((100, 100), faces, 0, body, 0), (10, 0, 40, 100))

    def test_retry_skips_when_only_a_narrow_strip_can_remain(self):
        faces = [(20, 12, 40, 32), (36, 22, 56, 42)]
        body = [(10, 0, 75, 100)]
        with self.assertRaises(Skip):
            crop_box((100, 100), faces, 0, body, 0)

    def test_reference_paths_expand_folders_and_deduplicate_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.png", root / "second.jpg"
            first.touch()
            second.touch()
            (root / "notes.txt").touch()
            self.assertEqual(reference_paths([first, root]), (first.resolve(), second.resolve()))

    def test_exif_orientation_and_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (20, 30)).save(path, exif=exif)
            self.assertEqual(read_image(path).size, (30, 20))
            data = path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_crop(Image.new("RGB", (10, 10)), path)
            self.assertEqual(path.read_bytes(), data)
