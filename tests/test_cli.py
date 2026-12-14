from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from PIL import Image

from solocrop.cli import DEMO, load_references, main, parse_args


class CliTests(unittest.TestCase):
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
