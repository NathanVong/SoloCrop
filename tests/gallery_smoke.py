"""Run the installed CLI on the README group photo and locate each saved crop."""
import argparse
from pathlib import Path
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


def check(model_dir, cutout=False, group_crop=False):
    source = pixels(GALLERY / "album/group.jpg")
    with tempfile.TemporaryDirectory() as work:
        for name, target in (("left", 1), ("standing", 3)):
            output = Path(work) / name
            command = ["solocrop", str(GALLERY / "album"), "-r", str(GALLERY / f"{name}.png"),
                       "-o", str(output), "--model-dir", str(model_dir)]
            if group_crop:
                empty_reference = Path(work) / "empty.png"
                Image.new("RGB", (64, 64)).save(empty_reference)
                command.extend(["-r", str(empty_reference)])
            if cutout or group_crop:
                command.append("--cutout" if cutout else "--group-crop")
            subprocess.run(command, check=True)
            if cutout or group_crop:
                with Image.open(output / "group.jpg.png") as photo:
                    rgba = np.asarray(photo.convert("RGBA"))
                crop, alpha = rgba[:, :, :3], rgba[:, :, 3]
                assert np.all(crop[alpha == 0] == 0)
                if cutout:
                    assert np.any(alpha == 0)
                scores = cv2.matchTemplate(source, crop, cv2.TM_CCORR_NORMED, mask=alpha)
            else:
                crop = pixels(output / "group.jpg")
                # JPEG can vary slightly between platforms.
                scores = cv2.matchTemplate(source, crop, cv2.TM_CCOEFF_NORMED)
            _, score, _, (l, t) = cv2.minMaxLoc(scores)
            h, w = crop.shape[:2]
            inside = [i for i, (x, y) in enumerate(CENTRES) if l <= x < l+w and t <= y < t+h
                      and (not (cutout or group_crop) or alpha[y-t, x-l])]
            if score < 0.95 or inside != [target]:
                raise AssertionError(f"{name}: correlation={score:.3f}, faces={inside}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home()/".solocrop/models")
    parser.add_argument("--cutout", action="store_true")
    parser.add_argument("--group-crop", action="store_true")
    args = parser.parse_args()
    check(args.model_dir, args.cutout, args.group_crop)
