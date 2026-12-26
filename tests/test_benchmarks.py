"""Guard the evaluation protocol without downloading photos or model weights."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from benchmarks import check_readme, check_reid
from benchmarks.full_body import HOLDOUT, MOTION, holdout_cases
from benchmarks.mot import iou, samples, tracks_from
from benchmarks.portraits import score, split_paths, trials
from benchmarks.run_reid import commands, run
from benchmarks.time_album import sample


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_runner_covers_all_scored_files(self):
        expected = {name.removesuffix("-single") for name, _, _ in check_reid.BENCHMARKS}
        self.assertEqual(set(commands(self.root)), expected)
        for script, _, *options in commands(self.root).values():
            self.assertEqual("--reid" in options, script not in {"mot.py", "portraits.py"})

    def test_timing_separates_new_photos_from_completed_crops_and_checks_both(self):
        examples = self.root / "face_recognition/examples"
        photos = examples / "knn_examples/test"
        photos.mkdir(parents=True)
        originals = (examples / "obama.jpg", examples / "obama2.jpg",
                     photos / "obama1.jpg", photos / "obama_and_biden.jpg")
        for path in originals:
            path.write_bytes(b"original")
        calls = []

        def simulate(command, env, **options):
            album, output = (command[command.index(flag) + 1] for flag in ("-i", "-o"))
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            calls.append(len(list(album.iterdir())))
            if not output.exists():
                output.mkdir()
                ext = ".jpg" if "-R" in command else ".jpg.png"
                for name in ("trip-01" + ext, "trip-02" + ext, "review.html"):
                    (output / name).touch()
            else:
                (output / "review-2.html").touch()

        with patch("benchmarks.time_album.subprocess.run", side_effect=simulate):
            self.assertTrue(all(t >= 0 for t in sample(self.root, self.root / "cache")))
            self.assertTrue(all(t >= 0 for t in sample(self.root, None, face_only=True)))
        self.assertEqual(calls, [3, 2, 3, 2])
        self.assertTrue(all(p.read_bytes() == b"original" for p in originals))
        with patch("benchmarks.time_album.subprocess.run"), self.assertRaisesRegex(RuntimeError, "two matched"):
            sample(self.root, None)

    def test_portraits_use_other_images_and_balanced_negative_identities(self):
        for sheets, totals, expected_views in ((False, 200, {2, 3}), (True, 100, {4})):
            cases = list(trials(50, sheets))
            self.assertEqual(len(cases), totals)
            self.assertEqual({case[0] for case in cases}, expected_views)
            self.assertEqual(len(set(cases)), totals)
            for _, people, subject, column in cases:
                self.assertEqual(len(people), 5 if sheets else 1)
                if column is None:
                    self.assertNotIn(subject, people)
                else:
                    self.assertEqual(people[column], subject)
            for subject in range(50):
                self.assertEqual(sum(ref == subject and col is None for _, _, ref, col in cases), len(expected_views))

    def test_portrait_score_requires_centre_coverage_and_excludes_other_centres(self):
        alpha = Image.new("L", (1250, 250), 255)
        self.assertEqual(score((250, 0, 500, 250), alpha, 1), ("pass", 1.0))
        self.assertEqual(score((250, 0, 500, 250), alpha, None)[0], "false_output")
        self.assertEqual(score((0, 0, 500, 250), alpha, 1)[0], "incorrect")
        self.assertEqual(score((375, 0, 500, 250), alpha, 1), ("incorrect", 0.5))
        alpha.putpixel((375, 125), 0)
        self.assertEqual(score((250, 0, 500, 250), alpha, 1)[0], "incorrect")

    def test_portrait_benchmark_rejects_incomplete_or_substituted_photos(self):
        with self.assertRaisesRegex(ValueError, "Expected 100"):
            split_paths(self.root, False)
        for index in range(100):
            folder = self.root / str(index)
            folder.mkdir()
            for n in range(5):
                (folder / f"{n}.jpg").touch()
        with self.assertRaisesRegex(ValueError, "differ"):
            split_paths(self.root, True)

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

    def test_passing_labels_need_supporting_measurements(self):
        examples = (
            ("mot17-02", "track,frame,present,result,iou,best_other_iou", "1,42,1,pass,0.71,0.72"),
            ("penn-0", "photo,instance,result,target_retention,bystander_foreground_fraction,body_iou",
             "a,2,pass,0.8999,0.009,0.91"),
            ("davis-motion", "sequence,frame,reference_sequence,instance,result,target_retention,"
             "labelled_bystander_fraction,body_iou", "a,1,a,1,pass,0.99,0.1001,0.99"),
            ("deepface", "photo,reference,present,reference_count,crop,iou,visible_box_coverage",
             "a,1,1,2,correct,0.9,0.79"),
            ("lfw-sheets", "photo,reference,present,usable_references,result,centre_coverage",
             "00-5,1,1,2,pass,nan"),
            ("lfw-portraits", "photo,reference,present,usable_references,result,centre_coverage",
             "00-5,1,0,0,skip,"),
        )
        for name, header, row in examples:
            (self.root / f"{name}.csv").write_text(f"{header}\n{row}\n", encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_reid.counts(self.root, name)

    @patch.object(check_readme, "BENCHMARKS", (("deepface", 5, 5),))
    def test_readme_cannot_keep_an_old_summary_above_a_new_table(self):
        path = self.root / "README.md"
        expected = [[("4/5", "80.0%"), ("5/5", "100.0%")]]
        example = ("# SoloCrop\n\nSoloCrop v1.2.2 passed 1 check.\n\n"
                   "<!-- benchmark-table:start -->\n"
                   "<!-- benchmark-table:end -->\n\n## More details\n")
        path.write_text(example, encoding="utf-8")
        with redirect_stdout(StringIO()):
            check_readme.verify(path, expected, "1.2.3", write=True)
            check_readme.verify(path, expected, "1.2.3")
        example = path.read_text(encoding="utf-8")
        self.assertTrue(example.startswith("# SoloCrop\n\nSoloCrop v1.2.3"))
        self.assertTrue(example.endswith("\n\n## More details\n"))
        self.assertIn("| DeepFace groups · 2 portraits | **4/5 (80.0%)** | 5/5 (100.0%) |", example)
        for old, new in [("v1.2.3", "v1.2.2"), ("2 checks", "3 checks"), ("10 trials", "9 trials"),
                         ("**80.0%**", "**90.0%**"), ("4/5", "3/5"), ("DeepFace", "LFW")]:
            path.write_text(example.replace(old, new), encoding="utf-8")
            with self.subTest(old=old), self.assertRaises(SystemExit):
                check_readme.verify(path, expected, "1.2.3")

    @patch.object(check_readme, "BENCHMARKS", (("penn-0", 36, 0),))
    def test_bilingual_score_update_keeps_absence_unscored_and_preserves_unknown_text(self):
        expected = [[("36/36", "100.0%")]]
        page = self.root / "reid-study.zh-Hant.md"
        section = check_readme.benchmark_section(page, expected, "1.2.3")
        self.assertIn("36 次測試分為 **1 項檢查**", section)
        self.assertIn("| Penn-Fudan · 開發組 | **36/36（100.0%）** | — |", section)
        page.write_text("Keep this paragraph.\n\n<!-- benchmark-table:start -->\n<!-- benchmark-table:end -->",
                        encoding="utf-8")
        with self.assertRaises(SystemExit):
            check_readme.verify(page, expected, "1.2.3", write=True)
        self.assertTrue(page.read_text(encoding="utf-8").startswith("Keep this paragraph."))

    def test_each_rate_must_meet_the_threshold_and_expected_count(self):
        with patch.object(check_reid, "BENCHMARKS", (("sample", 5, 5),)), redirect_stdout(StringIO()):
            for result, valid in [(((4, 5), (4, 5)), True), (((5, 5), (3, 5)), False),
                                  (((3, 5), (5, 5)), False), (((4, 4), (5, 5)), False)]:
                with patch.object(check_reid, "counts", return_value=result):
                    self.assertEqual(check_reid.verify(self.root), valid)

    def test_guide_checks_versions_and_bilingual_output_examples(self):
        pages = [self.root / f"guide{suffix}.md" for suffix in ("", ".zh-Hant")]
        example = ("# Guide\n\n```sh\nsolocrop -V\n```\n\n```text\nSoloCrop 1.2.3\n```\n"
                   "[Demo](https://raw.githubusercontent.com/NathanVong/SoloCrop/v1.2.3/group.jpg)\n")
        for page in pages:
            page.write_text(example, encoding="utf-8")
        with redirect_stdout(StringIO()):
            check_readme.check_commands(self.root, "guide", "1.2.3")
        pages[1].write_text(example.replace("SoloCrop 1.2.3", "SoloCrop 1.2.2"), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "examples differ"):
            check_readme.check_commands(self.root, "guide", "1.2.3")
        for page in pages:
            page.write_text(example.replace("v1.2.3", "v1.2.2"), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "example links"):
            check_readme.check_commands(self.root, "guide", "1.2.3")
