"""Guard the evaluation protocol without downloading photos or model weights."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import check_readme, check_reid
from benchmarks.full_body import HOLDOUT, MOTION, holdout_cases
from benchmarks.mot import iou, samples, tracks_from
from benchmarks.run_reid import commands, run


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_runner_covers_all_scored_files(self):
        expected = {name.removesuffix("-single") for name, _, _ in check_reid.BENCHMARKS}
        self.assertEqual(set(commands(self.root)), expected)
        for script, _, *options in commands(self.root).values():
            self.assertEqual("--reid" in options, script != "mot.py")

    def test_failed_inference_keeps_a_previous_result_intact(self):
        previous = self.root / "mot17-02.csv"
        previous.write_bytes(b"previous run")
        with patch("benchmarks.run_reid.subprocess.run", side_effect=subprocess.CalledProcessError(1, [])):
            with self.assertRaises(subprocess.CalledProcessError), redirect_stderr(StringIO()):
                run(self.root, self.root, only=["mot17-02"])
        self.assertEqual(previous.read_bytes(), b"previous run")
        self.assertEqual(list(self.root.iterdir()), [previous])

    def test_motion_profiles_use_other_frames_and_require_the_labels(self):
        for name, (_, last) in MOTION.items():
            folder = self.root / name
            folder.mkdir()
            for frame in range(last + 1):
                (folder / f"{frame:05d}.png").touch()
        profiles, cases = holdout_cases(self.root, motion=True)
        self.assertEqual(len(profiles), 17)
        self.assertEqual(sum(map(len, cases.values())), 68)
        for (sequence, _), references in profiles.items():
            self.assertEqual(len(references), 2)
            self.assertTrue(set(cases[sequence]).isdisjoint(f for f, _ in references))
        (self.root / "hike" / "00000.png").unlink()
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            holdout_cases(self.root, motion=True)

    def test_other_annotations_cannot_change_the_published_split(self):
        for sequence, (_, references, trials) in HOLDOUT.items():
            folder = self.root / sequence
            folder.mkdir()
            for frame in (*references, *trials, 100):
                (folder / f"{frame:05d}.png").touch()
        profiles, cases = holdout_cases(self.root)
        self.assertEqual(cases["judo"], (4, 12, 16, 24))
        self.assertEqual(profiles["judo", 2], [(0, None), (32, None)])
        self.assertEqual(sum(len(cases[name]) for name, _ in profiles), 24)

    def test_mot_excludes_invalid_people_and_uses_the_whole_track_for_absence(self):
        path = self.root / "gt.txt"
        lines = [f"{frame},1,10,11,60,200,1,1,0.95" for frame in range(51, 111)]
        lines += ["21,1,10,11,10,20,1,1,0.12", "130,1,10,11,60,200,1,1,0.01",
                  "200,2,20,20,20,40,1,1,1", "175,3,10,11,60,200,0,1,1",
                  "175,4,10,11,60,200,1,7,1"]
        path.write_text("\n".join(lines), encoding="utf-8")
        tracks = tracks_from(path)
        self.assertEqual(set(tracks), {1, 2})
        self.assertEqual(tracks[1][51][0], (9, 10, 69, 210))
        [(person, refs, positive, negative)] = samples(tracks)
        self.assertEqual((person, refs), (1, (51, 110)))
        self.assertEqual(len(set(positive + negative)), 8)
        self.assertTrue(all(51 < f < 110 for f in positive))
        self.assertTrue(all(f < 6 or 145 < f <= 200 for f in negative))
        self.assertEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 0.5)

    def test_missing_references_and_incorrect_skips_stay_in_the_denominator(self):
        path = self.root / "sample.csv"
        path.write_text("track,frame,present,result\n"
                        "1,1,1,pass\n1,2,1,skip\n1,3,1,no_reference\n"
                        "1,4,0,skip\n1,5,0,no_reference\n1,6,0,false_output\n", encoding="utf-8")
        self.assertEqual(check_reid.counts(self.root, "sample"), ((1, 3), (1, 3)))
        with path.open("a", encoding="utf-8") as data:
            data.write("1,1,1,pass\n")
        with self.assertRaisesRegex(ValueError, "Duplicate trial"):
            check_reid.counts(self.root, "sample")

    def test_single_and_multiple_references_cannot_mask_each_others_failures(self):
        path = self.root / "group.csv"
        path.write_text("photo,reference,present,reference_count,crop\n"
                        "a.jpg,A,1,1,skip\na.jpg,A,1,2,correct\n"
                        "a.jpg,B,0,1,skip\na.jpg,B,0,2,incorrect\n", encoding="utf-8")
        self.assertEqual(check_reid.counts(self.root, "group"), ((1, 1), (0, 1)))
        self.assertEqual(check_reid.counts(self.root, "group-single"), ((0, 1), (1, 1)))
        with path.open("a", encoding="utf-8") as data:
            data.write("b.jpg,B,1,3,skip\n")
        with self.assertRaisesRegex(ValueError, "Invalid reference count"):
            check_reid.counts(self.root, "group")

    def test_readme_cannot_keep_an_old_summary_above_a_new_table(self):
        path = self.root / "README.md"
        expected = [[("4/5", "80.0%"), ("5/5", "100.0%")]]
        example = ("SoloCrop v1.2.3 passed **2 checks** across 10 trials. Lowest **80.0%**.\n\n"
                   "<!-- benchmark-table:start -->\n"
                   "| Test | Present | Absent |\n| --- | ---: | ---: |\n"
                   "| Group | **4/5 (80.0%)** | 5/5 (100.0%) |\n"
                   "<!-- benchmark-table:end -->\n")
        path.write_text(example, encoding="utf-8")
        with redirect_stdout(StringIO()):
            check_readme.verify(path, expected, "1.2.3")
        for old, new in [("v1.2.3", "v1.2.2"), ("2 checks", "3 checks"), ("10 trials", "9 trials"),
                         ("**80.0%**", "**90.0%**"), ("4/5", "3/5")]:
            path.write_text(example.replace(old, new), encoding="utf-8")
            with self.subTest(old=old), self.assertRaises(SystemExit):
                check_readme.verify(path, expected, "1.2.3")

    def test_each_rate_must_meet_the_threshold_and_expected_count(self):
        with patch.object(check_reid, "BENCHMARKS", (("sample", 5, 5),)), redirect_stdout(StringIO()):
            for result, valid in [(((4, 5), (4, 5)), True), (((5, 5), (3, 5)), False),
                                  (((3, 5), (5, 5)), False), (((4, 4), (5, 5)), False)]:
                with patch.object(check_reid, "counts", return_value=result):
                    self.assertEqual(check_reid.verify(self.root), valid)
