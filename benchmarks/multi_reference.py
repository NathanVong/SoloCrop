"""Compare one and two reference photos on the same annotated albums."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from evaluate import area, contains, iou
from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.reid import AppearanceMatcher
from solocrop.segmentation import Segmenter, matched_matte
from solocrop.vision import Detector, ReferenceSet, Skip


def evaluate(checkout, model_dir, manifest, cutout=False, with_bystanders=False, group_crop=False, reid=False):
    cases = json.loads(manifest.read_text())
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != cases["revision"]:
        raise ValueError(f"Expected fixture revision {cases['revision']}")
    photos = checkout / cases["dataset"]
    detector = Detector(prepare(model_dir, include_body=not cutout))
    segmenter = Segmenter(model_dir) if cutout or group_crop or reid else None
    matcher = AppearanceMatcher(model_dir) if reid else None
    references = {}
    names = list(cases["references"])
    present_identities = {}
    for filename, person, *_ in cases["photos"]:
        present_identities.setdefault(filename, set()).add(person)

    last_filename = None
    for filename, target, face, box, *bystanders in cases["photos"]:
        other_centers = bystanders[0] if bystanders else []
        if with_bystanders and not other_centers:
            continue
        if filename != last_filename:
            image = read_image(photos / filename)
            predictions = segmenter.predict(image) if segmenter else None
            last_filename = filename
        scale = np.array(image.size * 2)
        start = names.index(target)
        absent = next(
            names[(start + offset) % len(names)] for offset in range(1, len(names))
            if names[(start + offset) % len(names)] not in present_identities[filename]
        )
        for person in (target, absent):
            if person not in references:
                references[person] = tuple(
                    matcher.reference(read_image(photos / path), detector, segmenter) if matcher
                    else detector.reference(read_image(photos / path))
                    for path in cases["references"][person]
                )
            portraits = references[person]
            profiles = (("1", portraits[:1]), ("2", portraits)) if matcher else (
                ("1", portraits[0]), ("2", ReferenceSet(portraits))
            )
            for size, ref in profiles:
                present = person == target
                overlap, coverage, detail = "", "", ""
                try:
                    if cutout:
                        matte = matched_matte(image, detector, ref, 0.52, predictions)
                        crop = np.array(matte.getbbox()) / scale

                        def includes(point):
                            return matte.getpixel((int(point[0] * image.width), int(point[1] * image.height)))
                    elif reid or group_crop:
                        if matcher:
                            frame, alpha = matcher.frame(image, detector, ref, 0.52, 0.04, predictions, segmenter=segmenter)
                        else:
                            frame, alpha = segmenter.group_frame(image, detector, ref, 0.52, 0.04, predictions)
                        crop = np.array(frame) / scale

                        def includes(point):
                            return contains(crop, point) and alpha.getpixel(
                                (int(point[0] * image.width), int(point[1] * image.height)))
                    else:
                        crop = np.array(detector.crop(image, ref, 0.52, 0.04)) / scale

                        def includes(point):
                            return contains(crop, point)
                    if present:
                        overlap = iou(crop, box)
                        shared = (
                            max(crop[0], box[0]), max(crop[1], box[1]),
                            min(crop[2], box[2]), min(crop[3], box[3]),
                        )
                        coverage = area(shared) / area(box)
                    correct = present and overlap >= 0.5 and coverage >= 0.8 and includes(face)
                    correct = correct and not any(includes(other) for other in other_centers)
                    outcome = "correct" if correct else "incorrect"
                except Skip as err:
                    outcome, detail = "skip", str(err)
                yield (filename, person, int(present), size, outcome,
                       round(overlap, 4) if overlap != "" else "",
                       round(coverage, 4) if coverage != "" else "", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("multi-reference.json"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--group-crop", action="store_true")
    modes.add_argument("--reid", action="store_true")
    modes.add_argument("--cutout", action="store_true")
    parser.add_argument("--with-bystanders", action="store_true",
                        help="Only score photos with annotated bystander faces")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "reference", "present", "reference_count", "crop", "iou", "visible_box_coverage", "skip_reason"])
    writer.writerows(evaluate(args.checkout, args.model_dir, args.cases, args.cutout, args.with_bystanders, args.group_crop, args.reid))
