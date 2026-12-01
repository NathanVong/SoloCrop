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


def check(model_dir):
    source = pixels(GALLERY / "album/group.jpg")
    with tempfile.TemporaryDirectory() as work:
        for name, target in (("left", 1), ("standing", 3)):
            output = Path(work) / name
            subprocess.run(["solocrop", str(GALLERY / "album"), "-r", str(GALLERY / f"{name}.png"),
                            "-o", str(output), "--model-dir", str(model_dir)], check=True)
            crop = pixels(output / "group.jpg")
            # JPEG recompression changes pixels slightly. Locate the saved crop
            # by correlation so the assertion tolerates small platform differences.
            scores = cv2.matchTemplate(source, crop, cv2.TM_CCOEFF_NORMED)
            _, score, _, (l, t) = cv2.minMaxLoc(scores)
            h, w = crop.shape[:2]
            inside = [i for i, (x, y) in enumerate(CENTRES) if l <= x < l+w and t <= y < t+h]
            if score < 0.95 or inside != [target]:
                raise AssertionError(f"{name}: correlation={score:.3f}, faces={inside}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home()/".solocrop/models")
    check(parser.parse_args().model_dir)
