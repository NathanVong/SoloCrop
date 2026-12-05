"""Measure crop quality on DAVIS when annotations select the best person mask."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from full_body import holdout_cases
from solocrop.cli import read_image
from solocrop.reid import appearance_matte
from solocrop.segmentation import Segmenter
from solocrop.vision import Skip


def evaluate(folder, model_dir):
    photos = folder / "JPEGImages" / "480p"
    labels = folder / "Annotations" / "480p"
    profiles, frames = holdout_cases(labels)
    segmenter = Segmenter(model_dir)
    for sequence, numbers in frames.items():
        people = [person for name, person in profiles if name == sequence]
        for number in numbers:
            photo = read_image(photos / sequence / f"{number:05d}.jpg")
            with Image.open(labels / sequence / f"{number:05d}.png") as label:
                annotated = np.array(label)
            foreground = (annotated > 0) & (annotated != 255)
            _, probabilities = segmenter.predict(photo)
            candidates = []
            for idx in range(len(probabilities)):
                try:
                    frame, mask = appearance_matte(photo, probabilities, idx, 0.04)
                except Skip:
                    continue
                candidates.append((frame, (np.asarray(mask) > 0) & foreground))
            for person in people:
                target = annotated == person
                bounds = Image.fromarray(target).getbbox()
                if bounds is None:
                    continue
                left, top, right, bottom = bounds
                target_area = np.count_nonzero(target)
                options = []
                for (x, y, r, b), visible in candidates:
                    kept = np.count_nonzero(visible & target)
                    retention = kept / target_area
                    bystanders = 1 - kept / max(1, np.count_nonzero(visible))
                    shared = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
                    iou = shared / ((r-x)*(b-y) + (right-left)*(bottom-top) - shared)
                    passed = retention >= 0.90 and bystanders <= 0.10 and iou >= 0.50
                    options.append((int(passed), retention, bystanders, iou))
                passed, retention, bystanders, iou = max(options, default=(0, 0, 0, 0))
                yield sequence, number, person, round(retention, 4), round(bystanders, 4), round(iou, 4), passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="DAVIS directory containing JPEGImages and Annotations")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sequence", "frame", "identity", "best_keep", "bystander_fraction", "iou", "pass"])
    writer.writerows(evaluate(args.folder, args.model_dir))
