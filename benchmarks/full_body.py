"""Score SoloCrop with held-out DAVIS 2017 frames and two reference portraits."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.reid import AppearanceMatcher
from solocrop.segmentation import Segmenter, matched_matte
from solocrop.vision import Detector, ReferenceSet, Skip, UnusableReference

# Each profile uses two frames outside the scoring frames. Image coordinates
# below are reference crops that contain only the intended face.
PROFILES = {
    ("dance-twirl", 1): [(8, (353, 21, 420, 89)), (76, (352, 54, 449, 155))],
    ("india", 3): [(16, (349, 174, 408, 235)), (72, (304, 216, 378, 290))],
    ("lab-coat", 3): [(28, (482, 13, 570, 103)), (44, (575, 44, 751, 222))],
    ("lab-coat", 4): [(28, (324, 17, 425, 120)), (44, (348, 59, 493, 201))],
    ("lab-coat", 5): [(28, (201, 74, 294, 164)), (44, (228, 108, 354, 232))],
}

FRAMES = {
    "dance-twirl": (0, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88),
    "india": (0, 8, 24, 32, 40, 48, 56, 64, 80),
    "lab-coat": (0, 8, 16, 24, 32, 40),
}


HOLDOUT_PEOPLE = {"breakdance": (1,), "judo": (1, 2), "loading": (1, 3), "parkour": (1,)}


def body_portrait(photos, labels, sequence, frame, person):
    with Image.open(labels / sequence / f"{frame:05d}.png") as mask:
        bounds = Image.fromarray(np.asarray(mask) == person).getbbox()
    if bounds is None:
        raise ValueError(f"Reference target is absent in {sequence} frame {frame}")
    return read_image(photos / sequence / f"{frame:05d}.jpg").crop(bounds)


def holdout_cases(labels):
    profiles, frames = {}, {}
    for sequence, identities in HOLDOUT_PEOPLE.items():
        numbers = sorted(int(file.stem) for file in (labels / sequence).glob("*.png"))
        if len(numbers) < 6:
            raise ValueError(f"Missing labelled frames for {sequence}")
        for person in identities:
            profiles[sequence, person] = [(numbers[0], None), (numbers[-1], None)]
        frames[sequence] = tuple(numbers[(len(numbers)-1) * index // 5] for index in range(1, 5))
    return profiles, frames


def portrait(path, box):
    crop = read_image(path).crop(box)
    return crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)


def evaluate(folder, model_dir, group_crop=False, reid=False, body_references=False, holdout=False):
    detector = Detector(prepare(model_dir, include_body=group_crop or reid))
    segmenter = Segmenter(model_dir)
    photos = folder / "JPEGImages" / "480p"
    labels = folder / "Annotations" / "480p"
    matcher = AppearanceMatcher(model_dir) if reid else None
    profiles, frames_by_sequence = holdout_cases(labels) if holdout else (PROFILES, FRAMES)
    references = {}
    for (sequence, person), examples in profiles.items():
        portraits = [portrait(photos / sequence / f"{frame:05d}.jpg", box)
                     for frame, box in examples if box is not None]
        if matcher is None:
            references[sequence, person] = ReferenceSet(tuple(detector.reference(image) for image in portraits))
            continue
        if body_references or holdout:
            # Use labels only to prepare reference photos from other frames.
            portraits.extend(body_portrait(photos, labels, sequence, frame, person) for frame, _ in examples)
        usable = []
        for image in portraits:
            try:
                usable.append(matcher.reference(image, detector, segmenter))
            except UnusableReference:
                continue
        references[sequence, person] = tuple(usable)
    for sequence, frames in frames_by_sequence.items():
        targets = [key for key in references if key[0] == sequence]
        absent = next(key for key in references if key[0] != sequence)
        for frame in frames:
            image = read_image(photos / sequence / f"{frame:05d}.jpg")
            with Image.open(labels / sequence / f"{frame:05d}.png") as mask:
                annotated = np.array(mask)
            predictions = segmenter.predict(image)
            for key in (*targets, absent):
                target = (annotated == key[1]) if key[0] == sequence else np.zeros_like(annotated, dtype=bool)
                present = target.any()
                if matcher and not references[key]:
                    yield sequence, frame, *key, int(present), "no_reference", "", "", "", ""
                    continue
                try:
                    if reid or group_crop:
                        if matcher:
                            frame_box, alpha = matcher.frame(image, detector, references[key], 0.52, 0.04, predictions, segmenter=segmenter)
                        else:
                            frame_box, alpha = segmenter.group_frame(image, detector, references[key], 0.52, 0.04, predictions)
                        matte = Image.new("L", image.size)
                        matte.paste(alpha.crop(frame_box), frame_box)
                    else:
                        matte = matched_matte(image, detector, references[key], 0.52, predictions)
                except Skip as error:
                    yield sequence, frame, *key, int(present), "skip", "", "", "", str(error)
                    continue
                if not present:
                    yield sequence, frame, *key, 0, "false_output", "", "", "", ""
                    continue
                kept = np.asarray(matte) != 0
                retained = np.count_nonzero(kept & target) / np.count_nonzero(target)
                scored_foreground = kept & (annotated > 0) & (annotated != 255)
                bystanders = np.count_nonzero(scored_foreground & ~target) / max(1, np.count_nonzero(scored_foreground))
                ys, xs = np.where(target)
                x, y, r, b = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                l, t, right, bottom = matte.getbbox()
                shared = max(0, min(right, r) - max(l, x)) * max(0, min(bottom, b) - max(t, y))
                overlap = shared / ((right-l)*(bottom-t) + (r-x)*(b-y) - shared)
                passed = retained >= 0.90 and bystanders <= 0.10 and overlap >= 0.50
                yield (sequence, frame, *key, 1, "pass" if passed else "partial",
                       round(retained, 4), round(bystanders, 4), round(overlap, 4), "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="DAVIS directory containing JPEGImages and Annotations")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--group-crop", action="store_true")
    modes.add_argument("--reid", action="store_true")
    parser.add_argument("--body-references", action="store_true",
                        help="Supply body crops from the reference frames alongside the original headshots")
    parser.add_argument("--holdout", action="store_true", help="Score additional sequences with independent body references")
    args = parser.parse_args()
    if (args.body_references or args.holdout) and not args.reid:
        parser.error("--body-references and --holdout require --reid")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sequence", "frame", "reference_sequence", "instance", "present", "result",
                     "target_retention", "labelled_bystander_fraction", "body_iou", "skip_reason"])
    writer.writerows(evaluate(args.folder, args.model_dir, args.group_crop, args.reid, args.body_references, args.holdout))
