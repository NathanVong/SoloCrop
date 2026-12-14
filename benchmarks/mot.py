"""Measure cross-frame person localization and rejection on MOT17-02 and MOT17-09."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.reid import AppearanceMatcher
from solocrop.segmentation import Segmenter
from solocrop.vision import Detector, Skip, UnusableReference


def tracks_from(path):
    tracks = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            frame, person, x, y, w, h, valid, category = map(int, row[:8])
            if valid == 1 and category == 1:
                # MOT coordinates are one-based. Pillow uses half-open boxes.
                tracks[person][frame] = ((x-1, y-1, x-1+w, y-1+h), float(row[8]))
    return tracks


def samples(tracks):
    """Choose trials using only annotations, before running any models."""
    # Both 1080p sequences have valid pedestrian labels on the final frame.
    length = max(max(track) for track in tracks.values())
    for person, track in sorted(tracks.items()):
        eligible = sorted(
            frame for frame, ((l, t, r, b), visibility) in track.items()
            if l > 0 and t > 0 and r < 1920 and b < 1080
            and b-t >= 180 and r-l >= 48 and visibility >= 0.80
        )
        if len(eligible) < 60:
            continue
        first, last = min(track), max(track)
        absent = [f for f in range(1, length + 1) if f < first - 15 or f > last + 15]
        present = [eligible[(len(eligible)-1)*i//5] for i in range(1, 5)]
        negatives = [absent[(len(absent)-1)*i//5] for i in range(1, 5)] if len(absent) >= 6 else []
        yield person, (eligible[0], eligible[-1]), present, negatives


def iou(a, b):
    l, t, r, bottom = a
    x, y, right, end = b
    common = max(0, min(r, right) - max(l, x)) * max(0, min(bottom, end) - max(t, y))
    return common / ((r-l)*(bottom-t) + (right-x)*(end-y) - common)


def evaluate(folder, model_dir):
    tracks = tracks_from(folder / "gt" / "gt.txt")
    detector = Detector(prepare(model_dir))
    matcher = AppearanceMatcher(model_dir)
    segmenter = Segmenter(model_dir)

    def photo(frame):
        return read_image(folder / "img1" / f"{frame:06d}.jpg")

    for person, pair, present, absent in samples(tracks):
        references = []
        for frame in pair:
            crop = photo(frame).crop(tracks[person][frame][0])
            try:
                references.append(matcher.reference(crop, detector, segmenter))
            except UnusableReference:
                continue
        for frame in present + absent:
            case = (person, *pair, frame, int(frame in present))
            if not references:
                yield (*case, "no_reference", "", "")
                continue
            image = photo(frame)
            try:
                frame_box, matte = matcher.frame(
                    image, detector, references, 0.52, 0.04, segmenter.predict(image), segmenter=segmenter
                )
            except Skip:
                yield (*case, "skip", "", "")
                continue
            if frame in absent:
                yield (*case, "false_output", "", "")
                continue
            l, t, _, _ = frame_box
            x, y, r, b = matte.crop(frame_box).getbbox()
            prediction = (x+l, y+t, r+l, b+t)
            overlap = iou(prediction, tracks[person][frame][0])
            rival = max((iou(prediction, other[frame][0]) for key, other in tracks.items()
                         if key != person and frame in other), default=0)
            passed = overlap >= 0.50 and overlap > rival
            yield (*case, "pass" if passed else "incorrect", round(overlap, 4), round(rival, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="MOT17-02-FRCNN or MOT17-09-FRCNN folder containing gt and img1")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["track", "first_ref", "last_ref", "frame", "present", "result", "iou", "best_other_iou"])
    writer.writerows(evaluate(args.folder, args.model_dir))
