"""Score body retention and bystander inclusion against Penn-Fudan instance masks."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from solocrop.cli import read_image
from solocrop.models import prepare
from solocrop.reid import AppearanceMatcher
from solocrop.segmentation import Segmenter, matched_matte
from solocrop.vision import Detector, Skip, UnusableReference


def evaluate(folder, model_dir, offset, cutout=False, group_crop=False, reid=False):
    detector = Detector(prepare(model_dir, include_body=not cutout))
    segmenter = Segmenter(model_dir) if cutout or group_crop or reid else None
    matcher = AppearanceMatcher(model_dir) if reid else None
    # Sample by filename, before checking face visibility or running detection.
    images = sorted((folder / "PNGImages").glob("*.png"))
    if len(images) != 170:
        raise ValueError(f"Expected the 170 Penn-Fudan PNG images, found {len(images)}")
    for path in images[offset::10]:
        image = read_image(path)
        with Image.open(folder / "PedMasks" / f"{path.stem}_mask.png") as mask:
            labels = np.array(mask)
        predictions = None
        for label in np.unique(labels[labels > 0]):
            rows, cols = np.where(labels == label)
            x, y = int(cols.min()), int(rows.min())
            right, bottom = int(cols.max()) + 1, int(rows.max()) + 1
            head = image.crop((x, y, right, y + max(1, (bottom-y)//3)))
            # Enlarging a small reference is allowed for every pedestrian.
            enlarged = head.resize((head.width * 2, head.height * 2))
            if matcher:
                try:
                    ref = (matcher.reference(enlarged, detector, segmenter),)
                except UnusableReference:
                    yield path.name, label, "no_reference", "", "", ""
                    continue
            else:
                faces, _ = detector.reference_embeddings(enlarged)
                if len(faces) == 1:
                    l, t, r, b = faces[0]
                    fx, fy = int(x + (l+r)/4), int(y + (t+b)/4)
                    usable = 0 <= fx < image.width and 0 <= fy < image.height and labels[fy, fx] == label
                else:
                    usable = False
                if not usable:
                    yield path.name, label, "no_reference", "", "", ""
                    continue
                ref = detector.reference(enlarged)
            try:
                if segmenter:
                    if predictions is None:
                        predictions = segmenter.predict(image)
                    if reid or group_crop:
                        if matcher:
                            frame, alpha = matcher.frame(image, detector, ref, 0.52, 0.04, predictions, segmenter=segmenter)
                        else:
                            frame, alpha = segmenter.group_frame(image, detector, ref, 0.52, 0.04, predictions)
                        l, t, r, b = frame
                        region = labels[t:b, l:r][np.asarray(alpha)[t:b, l:r] != 0]
                    else:
                        matte = matched_matte(image, detector, ref, 0.52, predictions)
                        l, t, r, b = matte.getbbox()
                        region = labels[np.asarray(matte) != 0]
                else:
                    l, t, r, b = detector.crop(image, ref, 0.52, 0.04)
                    region = labels[t:b, l:r]
            except Skip:
                yield path.name, label, "skip", "", "", ""
                continue
            kept = np.count_nonzero(region == label)
            retention = kept / len(rows)
            contamination = 1 - kept / max(1, np.count_nonzero(region))
            shared = max(0, min(r, right)-max(l, x)) * max(0, min(b, bottom)-max(t, y))
            iou = shared / ((r-l)*(b-t) + (right-x)*(bottom-y) - shared)
            passed = retention >= 0.90 and contamination <= 0.10 and iou >= 0.50
            yield path.name, label, "pass" if passed else "partial", round(retention, 4), round(contamination, 4), round(iou, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path.home()/".solocrop/models")
    parser.add_argument("--offset", type=int, choices=range(10), default=0,
                        help="Index of the first photo when sampling every tenth file (development: 0, second: 5, additional: 2)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cutout", action="store_true")
    modes.add_argument("--group-crop", action="store_true")
    modes.add_argument("--reid", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["photo", "instance", "result", "target_retention", "bystander_foreground_fraction", "body_iou"])
    writer.writerows(evaluate(args.folder, args.model_dir, args.offset, args.cutout, args.group_crop, args.reid))
