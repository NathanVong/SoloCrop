from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from solocrop.review import write_review


class ReviewTests(unittest.TestCase):
    def test_paths_reasons_and_repeat_runs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            photo = output / "合照 #1 & 2.jpg"
            rows = [("saved", photo, output / "crop.png", ""),
                    ("skipped", photo, None, "no match"),
                    ("error", photo, None, "<script>")]
            first = write_review(output, rows)
            second = write_review(output, [])
            self.assertEqual(second.name, "review-2.html")
            page = first.read_text(encoding="utf-8")
            self.assertIn(photo.as_uri(), page)
            self.assertIn("no match", page)
            self.assertIn("&lt;script&gt;", page)
            self.assertEqual(page.count("<img "), 4)
