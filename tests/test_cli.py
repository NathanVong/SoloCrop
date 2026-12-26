from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from solocrop.cli import DEMO, album_jobs, load_references, main, parse_args, read_image


class CliTests(unittest.TestCase):
    def test_nested_album_preserves_paths_and_resumes_without_models(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()) as stream:
            album = Path(work).resolve()
            refs = album / "refs"
            refs.mkdir()
            Image.new("RGB", (10, 12)).save(refs / "portrait.jpg")
            (refs / "other").mkdir()
            Image.new("RGB", (10, 12)).save(refs / "other" / "unused.jpg")
            for name, color in (("Day 1 & 2", "red"), ("第三天", "blue")):
                (album / name).mkdir()
                Image.new("RGB", (10, 12), color).save(album / name / "1.png")
            output = album / "solocrop-output"
            args = ["-i", str(album), "-r", str(refs), "-bsR"]
            with patch("solocrop.cli.prepare_cropper", return_value=read_image) as prepare:
                self.assertEqual(main(args), 0)
                prepare.assert_called_once()
                for name in ("Day 1 & 2", "第三天"):
                    original = read_image(album / name / "1.png")
                    saved = read_image(output / name / "1.png.png")
                    self.assertEqual(saved.tobytes(), original.tobytes())
                self.assertFalse((output / "refs").exists())
                prepare.reset_mock()
                self.assertEqual(main(args), 0)
                prepare.assert_not_called()
            self.assertIn("Saved 0, skipped 2, errors 0", stream.getvalue())
            review = (output / "review-2.html").read_text(encoding="utf-8")
            self.assertIn("Day 1 &amp; 2", review)
            self.assertIn("第三天", review)
            self.assertEqual(review.count("<img "), 4)
            self.assertIn("Existing output / 現有輸出", review)
            self.assertIn('for="existing">Existing output / 現有輸出 (2)', review)
            self.assertIn('for="skipped">Skipped / 已略過 (0)', review)
            self.assertFalse((output / output.name).exists())

    def test_completed_album_can_be_reviewed_without_image_libraries(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            ref = folder / "portrait.jpg"
            ref.touch()
            (folder / "photo.jpg").touch()
            (folder / "solocrop-output").mkdir()
            Image.new("RGB", (10, 10)).save(folder / "solocrop-output" / "photo.jpg.png")
            script = """
import sys
from solocrop.cli import main
assert main(['-i', sys.argv[1], '-r', sys.argv[2], '-bsR']) == 0
assert not {'cv2', 'dlib', 'torch', 'onnxruntime', 'PIL'} & sys.modules.keys()
"""
            subprocess.run([sys.executable, "-c", script, str(folder), str(ref)], check=True,
                           stdout=subprocess.DEVNULL)
            self.assertTrue((folder / "solocrop-output" / "review.html").is_file())

    def test_directory_in_place_of_a_crop_is_not_a_completed_job(self):
        with TemporaryDirectory() as work, redirect_stderr(StringIO()) as errors, redirect_stdout(StringIO()):
            album = Path(work)
            (album / "one.jpg").touch()
            ref = album / "portrait.jpg"
            ref.touch()
            (album / "solocrop-output" / "one.jpg.png").mkdir(parents=True)
            with patch("solocrop.cli.prepare_cropper") as prepare:
                self.assertEqual(main(["-i", str(album), "-r", str(ref), "-bsR"]), 1)
                prepare.assert_not_called()
            self.assertIn("Output path must be a regular file", errors.getvalue())

    def test_empty_crop_is_reported_without_overwriting_it_or_blocking_other_photos(self):
        with TemporaryDirectory() as work, redirect_stderr(StringIO()) as errors, redirect_stdout(StringIO()) as out:
            album = Path(work)
            output = album / "solocrop-output"
            output.mkdir()
            for name in ("one.jpg", "two.jpg", "ref.jpg"):
                Image.new("RGB", (10, 12)).save(album / name)
            (output / "one.jpg").touch()
            with patch("solocrop.cli.prepare_cropper", return_value=read_image):
                self.assertEqual(main([work, "-r", str(album / "ref.jpg"), "-sR"]), 1)
            self.assertIn("Empty output file", errors.getvalue())
            self.assertIn("Saved 1, skipped 0, errors 1", out.getvalue())
            self.assertEqual((output / "one.jpg").stat().st_size, 0)
            self.assertEqual(read_image(output / "two.jpg").size, (10, 12))
            self.assertIn('class="error"', (output / "review.html").read_text(encoding="utf-8"))

    def test_racing_batch_keeps_the_first_crop(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()) as stream:
            album = Path(work)
            ref = album / "portrait.jpg"
            ref.touch()
            (album / "photo.jpg").touch()
            output = album / "solocrop-output"
            result = output / "photo.jpg"

            def finish_elsewhere(path):
                result.write_bytes(b"first")
                return Image.new("RGB", (5, 5))

            with patch("solocrop.cli.prepare_cropper", return_value=finish_elsewhere):
                self.assertEqual(main(["-i", str(album), "-r", str(ref), "-R"]), 0)
            self.assertEqual(result.read_bytes(), b"first")
            self.assertIn("Saved 0, skipped 1, errors 0", stream.getvalue())
            self.assertIn('class="existing"', (output / "review.html").read_text(encoding="utf-8"))

    def test_subfolders_are_opt_in_and_only_missing_photos_are_processed(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            album = Path(work).resolve()
            output = album / "picks"
            nested = album / "Day 1" / "A"
            nested.mkdir(parents=True)
            for path in (album / "ref.png", album / "image.png", nested / "image.png"):
                Image.new("RGB", (2, 3)).save(path)
            ref = album / "ref.png"
            self.assertEqual(list(album_jobs(album, output, [ref], recursive=False, png=False)),
                             [(album / "image.png", output / "image.png")])
            output.mkdir()
            (output / "image.png").write_bytes(b"unchanged")
            crop = Mock(side_effect=read_image)
            with patch("solocrop.cli.prepare_cropper", return_value=crop):
                self.assertEqual(main([str(album), "--recursive", "-o", str(output), "-r", str(ref)]), 0)
            crop.assert_called_once_with(nested / "image.png")
            self.assertEqual((output / "image.png").read_bytes(), b"unchanged")
            self.assertTrue((output / "Day 1" / "A" / "image.png").is_file())

    def test_recursive_mode_skips_loops_and_rejects_redirected_writes(self):
        with TemporaryDirectory() as work, redirect_stderr(StringIO()) as errors:
            root = Path(work).resolve()
            album, output = root / "album", root / "out"
            (album / "one").mkdir(parents=True)
            output.mkdir()
            try:
                (album / "one" / "loop").symlink_to(album, target_is_directory=True)
                (output / "one").symlink_to(root, target_is_directory=True)
            except OSError:
                self.skipTest("Directory symlinks are unavailable")
            (album / "one" / "photo.jpg").touch()
            (root / "ref.jpg").touch()
            with patch("solocrop.cli.prepare_cropper") as prepare:
                self.assertEqual(main(["-s", str(album), "-o", str(output), "-r", str(root / "ref.jpg")]), 1)
                prepare.assert_not_called()
            self.assertIn("separate output tree", errors.getvalue())
            self.assertFalse((root / "photo.jpg").exists())

    def test_help_does_not_import_inference_libraries(self):
        script = """
import sys
from solocrop.cli import main
try:
    main(['-h'])
except SystemExit as status:
    assert status.code == 0
    assert not {'cv2', 'torch', 'dlib', 'onnxruntime'} & sys.modules.keys()
else:
    raise AssertionError('help did not exit')
"""
        subprocess.run([sys.executable, "-c", script], check=True, stdout=subprocess.DEVNULL)

    def test_copies_and_unreadable_photos_cannot_outvote_valid_references(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as warnings:
            paths = [Path(tmp) / name for name in ("front.png", "copy.png", "bad.jpg", "side.png")]
            photo = Image.new("RGB", (80, 100), "blue")
            photo.save(paths[0])
            photo.save(paths[1])
            paths[2].write_bytes(b"broken")
            Image.new("RGB", (80, 100), "red").save(paths[3])
            detector = Mock()
            detector.reference.side_effect = ["front", "side"]
            self.assertEqual(load_references(paths, detector, None, None), ["front", "side"])
            self.assertEqual(detector.reference.call_count, 2)
            self.assertIn("Duplicate photo", warnings.getvalue())
            self.assertIn("無法讀取相片", warnings.getvalue())
            with self.assertRaisesRegex(ValueError, "Cannot read photo"):
                load_references([paths[2]], detector, None, None)

    def test_model_errors_do_not_look_like_corrupt_reference_photos(self):
        detector = Mock()
        detector.reference.side_effect = RuntimeError("Model failure")
        with self.assertRaisesRegex(ValueError, "Model failure"):
            load_references([DEMO / "left.png"] * 2, detector, None, None)

    def test_short_flags_and_positional_syntax_are_equivalent(self):
        short = parse_args(["-i", "my album", "-r", "refs", "-r", "side.jpg", "-o", "out",
                            "-bR", "-p", ".12", "-t", ".46", "-m", "weights"])
        legacy = parse_args(["my album", "--reference", "refs", "--reference", "side.jpg",
                             "--output", "out", "--reid", "--review", "--padding", "0.12",
                             "--threshold", "0.46", "--model-dir", "weights"])
        self.assertEqual(short, legacy)
        self.assertEqual(short.reference, [Path("refs"), Path("side.jpg")])
        self.assertTrue(short.reid and short.review)

    def test_demo_and_separate_modes(self):
        demo = parse_args(["-dR"])
        self.assertEqual(demo.folder, DEMO / "album")
        self.assertEqual(demo.output, Path("solocrop-demo"))
        self.assertTrue(demo.review)
        self.assertEqual(demo, parse_args(["--demo", "--review"]))
        for flag, mode in [("-g", "group_crop"), ("-c", "cutout"), ("-b", "reid")]:
            with self.subTest(flag=flag):
                args = parse_args([flag, "-r", "ref", "--input", "album"])
                self.assertTrue(getattr(args, mode))
                self.assertEqual(args.folder, Path("album"))
                self.assertIsNone(args.output)

    def test_invalid_combinations_fail_before_loading_models(self):
        for line in ["-i album", "-r ref", "album -d", "-i album -d", "-d -r ref",
                     "album -i other -r ref", "-d -bc", "-gc -d", "-d -t 0", "-d -p 1.1",
                     "-d -p abc", "-d -t nan", "-d -o", "-d --unknown"]:
            with self.subTest(line=line), redirect_stderr(StringIO()) as stream:
                with self.assertRaises(SystemExit) as error:
                    parse_args(line.split())
                self.assertEqual(error.exception.code, 2)
                self.assertIn("solocrop -h", stream.getvalue())
                self.assertRegex(stream.getvalue(), r"SoloCrop｜.* / [一-鿿]")

    def test_missing_input_directory_shows_the_path_in_both_languages(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as stream:
            missing = str(Path(tmp) / "missing album")
            self.assertEqual(main(["-i", missing, "-r", "ref.jpg"]), 1)
            self.assertIn("File or folder not found", stream.getvalue())
            self.assertIn("找不到檔案或資料夾", stream.getvalue())
            self.assertIn("missing album", stream.getvalue())

    def test_help_and_version_exit_without_an_album(self):
        for args in ([], ["-h"], ["--help"], ["-V"], ["--version"]):
            with self.subTest(args=args), redirect_stdout(StringIO()) as stream:
                with self.assertRaises(SystemExit) as status:
                    parse_args(args)
                self.assertEqual(status.exception.code, 0)
                if args in (["-V"], ["--version"]):
                    self.assertIn("SoloCrop ", stream.getvalue())
                else:
                    self.assertIn("solocrop -i album -r refs -bR", stream.getvalue())
                    self.assertIn("範例", stream.getvalue())
