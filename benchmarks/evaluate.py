"""Evaluate the shipping crop code on the pinned, manually labelled fixture set."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.vision import Detector, Skip


def contains(box, point):
    x, y = point
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    shared = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return shared / (area(a) + area(b) - shared)


def evaluate(checkout, model_dir):
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != cases["revision"]:
        raise ValueError(f"Expected face_recognition revision {cases['revision']}")
    examples = checkout / "examples"
    detector = Detector(prepare(model_dir))
    references = {}
    for name, file in cases["references"].items():
        _, vectors = detector.embeddings(read_image(examples / file))
        if len(vectors) != 1:
            raise ValueError(f"{file}: expected one reference face, got {len(vectors)}")
        references[name] = vectors[0]

    for path, labels in cases["photos"].items():
        photo = read_image(examples / path)
        scale = np.array(photo.size * 2)
        faces, features = detector.embeddings(photo)
        for name, ref in references.items():
            label = labels.get(name)
            hits = [box / scale for box, vec in zip(faces, features) if np.linalg.norm(vec-ref) <= 0.52]
            face_ok = bool(label and len(hits) == 1 and contains(hits[0], label[0]))
            overlap = ""
            try:
                crop = np.array(detector.crop(photo, ref, 0.52, 0.04)) / scale
                overlap = round(iou(crop, label[1]), 4) if label else ""
                other_inside = any(contains(crop, center) for person, (center, _) in labels.items()
                                   if person != name)
                correct = bool(label and contains(crop, label[0]) and not other_inside and overlap >= 0.5)
                outcome = "correct" if correct else "incorrect"
                reason = ""
            except Skip as err:
                outcome, reason = "skip", str(err)
            yield (name, path, int(bool(label)), len(hits), int(face_ok), outcome, overlap, reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    args = parser.parse_args()
    rows = list(evaluate(args.checkout, args.model_dir))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["reference", "photo", "present", "face_matches", "correct_face", "crop", "iou", "skip_reason"])
    writer.writerows(rows)
