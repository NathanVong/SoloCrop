import tempfile
import unittest
from pathlib import Path

from PIL import Image
from solocrop.cli import read_image, save_crop
from solocrop.vision import crop_box, Skip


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

    def test_unidentified_overlapping_body_is_skipped(self):
        with self.assertRaises(Skip):
            crop_box((100, 100), self.faces[:1], 0, [self.people[0], (58, 12, 90, 87)], 0)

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
