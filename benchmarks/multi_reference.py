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
from solocrop.vision import Detector, ReferenceSet, Skip


def evaluate(checkout, model_dir, manifest):
    cases = json.loads(manifest.read_text())
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != cases["revision"]:
        raise ValueError(f"Expected fixture revision {cases['revision']}")
    photos = checkout / cases["dataset"]
    detector = Detector(prepare(model_dir))
    references = {
        name: tuple(detector.reference(read_image(photos / path)) for path in paths)
        for name, paths in cases["references"].items()
    }
    names = list(references)
    present_identities = {}
    for filename, person, *_ in cases["photos"]:
        present_identities.setdefault(filename, set()).add(person)

    for filename, target, face, box, *bystanders in cases["photos"]:
        other_centers = bystanders[0] if bystanders else []
        image = read_image(photos / filename)
        scale = np.array(image.size * 2)
        start = names.index(target)
        absent = next(
            names[(start + offset) % len(names)] for offset in range(1, len(names))
            if names[(start + offset) % len(names)] not in present_identities[filename]
        )
        for person in (target, absent):
            portraits = references[person]
            for size, ref in (("1", portraits[0]), ("2", ReferenceSet(portraits))):
                present = person == target
                overlap, coverage, detail = "", "", ""
                try:
                    crop = np.array(detector.crop(image, ref, 0.52, 0.04)) / scale
                    if present:
                        overlap = iou(crop, box)
                        shared = (
                            max(crop[0], box[0]), max(crop[1], box[1]),
                            min(crop[2], box[2]), min(crop[3], box[3]),
                        )
                        coverage = area(shared) / area(box)
                    correct = present and overlap >= 0.5 and coverage >= 0.8 and contains(crop, face)
                    correct = correct and not any(contains(crop, other) for other in other_centers)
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
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "reference", "present", "reference_count", "crop", "iou", "visible_box_coverage", "skip_reason"])
    writer.writerows(evaluate(args.checkout, args.model_dir, args.cases))
