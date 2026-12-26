"""Evaluate different-photo identification in LFW portraits and five-way contact sheets."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.reid import AppearanceMatcher
from solocrop.segmentation import Segmenter
from solocrop.vision import Detector, Skip, UnusableReference

# First five photos of each eligible person in the pinned LFW subset. Include
# paths and file hashes so a modified checkout cannot silently change a trial.
PHOTOS_SHA256 = "9fc7f60bcc8ae4b436f9817992cdae52b6959fbdc686fbda1dcbcdb624d9e770"
SIDE = 250


def split_paths(photos, held_out):
    """Pick the same 100 identities in every checkout, before running recognition."""
    groups = [sorted(group.glob("*.jpg")) for group in photos.iterdir() if group.is_dir()]
    eligible = [group[:5] for group in groups if len(group) >= 5]
    eligible.sort(key=lambda group: sha256(group[0].parent.name.encode("utf-8")).digest())
    if len(eligible) != 100:
        raise ValueError(f"Expected 100 identities with five portraits, found {len(eligible)}")
    digest = sha256()
    for group in eligible:
        for path in group:
            digest.update(path.relative_to(photos).as_posix().encode("utf-8") + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    if digest.hexdigest() != PHOTOS_SHA256:
        raise ValueError("LFW photos differ from the pinned subset in docs/reid-study.md")
    return eligible[50:] if held_out else eligible[:50]


def trials(count, sheets):
    """Use every identity equally often as a present and an absent reference."""
    width = 5 if sheets else 1
    if count < 2 * width or count % (2 * width):
        raise ValueError("The split must contain an even number of complete panels")
    for view in ((4,) if sheets else (2, 3)):
        for first in range(0, count, width):
            people = tuple(range(first, first + width))
            for column, person in enumerate(people):
                yield view, people, person, column
                yield view, people, (person + count // 2) % count, None


def photo(group, view):
    image = read_image(group[view])
    if image.size != (SIDE, SIDE):
        raise ValueError(f"Unexpected portrait dimensions in {group[view]}")
    return image


def panel(groups, people, view):
    if len(people) == 1:
        return photo(groups[people[0]], view)
    image = Image.new("RGB", (len(people) * SIDE, SIDE))
    for column, person in enumerate(people):
        image.paste(photo(groups[person], view), (column * SIDE, 0))
    return image


def score(frame, alpha, column):
    """Measure which centred portrait remains visible, independently of the background."""
    if column is None:
        return "false_output", ""
    l, t, r, b = frame
    y = SIDE // 2

    def visible(x):
        return l <= x < r and t <= y < b and alpha.getpixel((x, y)) > 0

    centres = [x // SIDE for x in range(y, alpha.width, SIDE) if visible(x)]
    x = column * SIDE + y
    box = (max(l, x - 50), max(t, y - 50), min(r, x + 50), min(b, y + 50))
    coverage = 0
    if box[0] < box[2] and box[1] < box[3]:
        coverage = np.count_nonzero(np.asarray(alpha.crop(box))) / 10000
    return "pass" if centres == [column] and coverage >= 0.8 else "incorrect", coverage


def evaluate(folder, model_dir, held_out, sheets):
    groups = split_paths(folder, held_out)
    detector = Detector(prepare(model_dir))
    segmenter = Segmenter(model_dir)
    matcher = AppearanceMatcher(model_dir)
    profiles = {}
    for index, group in enumerate(groups):
        profiles[index] = []
        for view in (0, 1):
            try:
                profiles[index].append(matcher.reference(photo(group, view), detector, segmenter))
            except UnusableReference:
                continue
    previous = None
    for view, people, identity, column in trials(len(groups), sheets):
        if previous != (view, people):
            image = panel(groups, people, view)
            predictions = segmenter.predict(image)
            previous = view, people
        label = f"{people[0]:02d}-{view + 1}"
        refs = profiles[identity]
        case = (label, identity, int(column is not None), len(refs))
        if not refs:
            yield (*case, "no_reference", "")
            continue
        try:
            frame, alpha = matcher.frame(image, detector, refs, 0.52, 0.04, predictions, segmenter=segmenter)
        except Skip:
            yield (*case, "skip", "")
            continue
        yield (*case, *score(frame, alpha, column))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--held-out", action="store_true", help="Use the second, disjoint set of 50 identities")
    parser.add_argument("--sheets", action="store_true", help="Use the fifth image on a five-person contact sheet")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "reference", "present", "usable_references", "result", "centre_coverage"])
    writer.writerows(evaluate(args.folder, args.model_dir, args.held_out, args.sheets))
