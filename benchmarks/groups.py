"""Test isolation on dlib's PASCAL VOC photos with at least three annotated faces."""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.segmentation import Segmenter, matched_matte, render_cutout
from solocrop.vision import Detector, Skip


def evaluate(folder, model_dir, gallery, cutout=False):
    detector = Detector(prepare(model_dir, include_body=not cutout))
    segmenter = Segmenter(model_dir) if cutout else None
    negative = read_image(Path(__file__).resolve().parents[1] / "docs/gallery/collins-ref.jpg")
    absent = detector.reference(negative)
    for split in ("training", "testing"):
        for record in ET.parse(folder / f"{split}.xml").findall(".//image"):
            boxes = record.findall("box")
            if len(boxes) < 3:
                continue
            path = folder / record.get("file")
            photo = read_image(path)
            centers = []
            refs = []
            for box in boxes:
                x, y, w, h = (int(box.get(k)) for k in ("left", "top", "width", "height"))
                centers.append((x+w/2, y+h/2))
                region = photo.crop((x-w//3, y-h//3, x+w+w//3, y+h+h//3)).resize((180, 180))
                try:
                    refs.append(detector.reference(region))
                except ValueError:
                    refs.append(None)
            predictions = segmenter.predict(photo) if segmenter else None
            for i, ref in enumerate([*refs, absent]):
                target = i if i < len(refs) else "absent"
                if ref is None:
                    yield path.name, target, "unusable reference"
                    continue
                try:
                    if cutout:
                        matte = matched_matte(photo, detector, ref, 0.52, predictions)
                        included = [j for j, (x, y) in enumerate(centers) if matte.getpixel((int(x), int(y)))]
                        crop = render_cutout(photo, matte, 0.04) if gallery else None
                    else:
                        l, t, r, b = detector.crop(photo, ref, 0.52, 0.04)
                        included = [j for j, (x, y) in enumerate(centers) if l <= x < r and t <= y < b]
                        crop = photo.crop((l, t, r, b)) if gallery else None
                except Skip as error:
                    yield path.name, target, "skip: " + str(error)
                    continue
                ok = included == [i]
                if gallery and ok:
                    gallery.mkdir(parents=True, exist_ok=True)
                    suffix = ".png" if cutout else ".jpg"
                    crop.save(gallery / f"{path.stem}-{i}{suffix}", quality=95)
                yield path.name, target, "isolated" if ok else "incorrect"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path.home()/".solocrop/models")
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--cutout", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "target_index", "result"])
    writer.writerows(evaluate(args.folder, args.model_dir, args.gallery, args.cutout))
