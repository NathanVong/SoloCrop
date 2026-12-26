"""Run the installed CLI on the README group photo and locate each saved crop."""
import argparse
from pathlib import Path
from shutil import copyfile
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

GALLERY = Path(__file__).resolve().parents[1] / "docs/gallery/six"
# Face centres from dlib's XML for PASCAL VOC 2008_002470, in original pixels.
CENTRES = [(300, 207), (77, 178), (164, 184), (351, 77), (255, 96), (196, 104)]


def pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def check_subfolders(work, model_dir, expected):
    album = work / "trip"
    reference = album / "refs"
    reference.mkdir(parents=True)
    copyfile(GALLERY / "left.png", reference / "left.png")
    names = [Path(day) / "group.jpg" for day in ("day-1", "day-2")]
    for name in names:
        (album / name).parent.mkdir()
        copyfile(GALLERY / "album/group.jpg", album / name)
    output = album / "solocrop-output"
    command = ["solocrop", "-i", str(album), "-r", str(reference), "-sR", "-m"]
    subprocess.run(command + [str(model_dir.resolve())], cwd=work, check=True)
    assert (output / "review.html").is_file()
    for name in names:
        np.testing.assert_array_equal(pixels(output / name), expected)
    # Repeating a completed batch should not load or download models.
    empty_cache = work / "unused-models"
    subprocess.run(command + [str(empty_cache)], cwd=work, check=True)
    assert not empty_cache.exists()
    review = (output / "review-2.html").read_text(encoding="utf-8")
    assert review.count("<article ") == review.count('<article class="existing">') == 2
    for name in names:
        assert str(name) in review
    assert sorted(path.relative_to(output) for path in output.rglob("*.jpg")) == names


def check(model_dir, mode=None, demo=False):
    source = pixels(GALLERY / "album/group.jpg")
    if mode == "reid" and not demo:
        # Same-photo matching can succeed without evaluating the body
        # network. Also check the packaged ONNX backend on real pixels.
        from solocrop.reid import AppearanceMatcher

        matcher = AppearanceMatcher(model_dir)
        crops = [Image.fromarray(pixels(GALLERY / name / "group.jpg")) for name in ("left", "standing")]
        vectors = matcher.embed(crops)
        assert vectors.shape == (2, 512)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-5)
    with tempfile.TemporaryDirectory() as work:
        targets = (("left", 1),) if demo else (("left", 1), ("standing", 3))
        for name, target in targets:
            command = ["solocrop", "-m", str(model_dir.resolve())]
            if demo:
                output = Path(work) / "solocrop-demo"
                command.append("-dR")
            else:
                output = Path(work) / name
                command.extend(["-i", str(GALLERY / "album"), "-r", str(GALLERY / f"{name}.png"), "-o", str(output)])
            if mode == "group-crop" and not demo:
                empty_reference = Path(work) / "empty.png"
                Image.new("RGB", (64, 64)).save(empty_reference)
                command.extend(["-r", str(empty_reference)])
            if mode:
                command.append(f"--{mode}")
            subprocess.run(command, cwd=work, check=True)
            if demo:
                assert (output / "review.html").is_file()
            if mode:
                with Image.open(output / "group.jpg.png") as photo:
                    rgba = np.asarray(photo.convert("RGBA"))
                crop, alpha = rgba[:, :, :3], rgba[:, :, 3]
                assert np.all(crop[alpha == 0] == 0)
                if mode == "cutout":
                    assert np.any(alpha == 0)
                scores = cv2.matchTemplate(source, crop, cv2.TM_CCORR_NORMED, mask=alpha)
            else:
                crop = pixels(output / "group.jpg")
                # JPEG can vary slightly between platforms.
                scores = cv2.matchTemplate(source, crop, cv2.TM_CCOEFF_NORMED)
            _, score, _, (l, t) = cv2.minMaxLoc(scores)
            h, w = crop.shape[:2]
            inside = [i for i, (x, y) in enumerate(CENTRES) if l <= x < l+w and t <= y < t+h
                      and (not mode or alpha[y-t, x-l])]
            if score < 0.95 or inside != [target]:
                raise AssertionError(f"{name}: correlation={score:.3f}, faces={inside}")
        if not mode and not demo:
            check_subfolders(Path(work), model_dir, pixels(Path(work) / "left/group.jpg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home()/".solocrop/models")
    parser.add_argument("--demo", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("cutout", "group-crop", "reid"):
        modes.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    args = parser.parse_args()
    check(args.model_dir, args.mode, args.demo)
