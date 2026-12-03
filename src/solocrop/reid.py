"""Face and person appearance matching for segmented album photos."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .models import ensure_model
from .segmentation import group_matte, select_mask
from .vision import ReferenceSet, Skip, UnusableReference

WEIGHTS_BASE = "https://github.com/PINTO0309/BoT-SORT-ONNX-TensorRT/releases/download/onnx/"
WEIGHTS_NAME = "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0_Nx3x256x128.onnx"
WEIGHTS_SHA256 = "65e4b18b8a2e6c6b27d3c7720a15c0d49cfe7b226b6a2250c223fbfd24e991c7"
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


@dataclass(frozen=True)
class AppearanceReference:
    face: tuple
    body: np.ndarray | None
    patch: np.ndarray | None
    close_face: bool


def clipped_box(box, size):
    left, top, right, bottom = box
    return (max(0, math.floor(left)), max(0, math.floor(top)),
            min(size[0], math.ceil(right)), min(size[1], math.ceil(bottom)))


def clear_match(scores, minimum, margin):
    if len(scores) == 0:
        return None
    best = int(np.argmax(scores))
    if scores[best] < minimum:
        return None
    if len(scores) > 1 and scores[best] - np.partition(scores, -2)[-2] < margin:
        return None
    return best


def find_patch(image, patch):
    """Locate an unchanged crop, including common resizes of a saved crop."""
    if patch is None:
        return None
    height, width = patch.shape[:2]
    for factor in (1, 0.5, 2):
        w, h = round(width * factor), round(height * factor)
        if min(w, h) < 16 or w > image.shape[1] or h > image.shape[0]:
            continue
        candidate = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
        errors = cv2.matchTemplate(image, candidate, cv2.TM_SQDIFF_NORMED)
        error, _, (left, top), _ = cv2.minMaxLoc(errors)
        if error > (0.025 if factor != 1 else 0.002):
            continue
        # A repeated texture can look identical at multiple locations.
        errors[max(0, top - h // 6):top + h // 6 + 1,
               max(0, left - w // 6):left + w // 6 + 1] = 1
        if float(errors.min()) <= max(0.003, 1.4 * error):
            continue
        original = image[top:top + h, left:left + w]
        reconstructed = cv2.resize(original, (width, height), interpolation=cv2.INTER_CUBIC)
        # Verify the pixels after undoing the change in scale. This rejects
        # false matches where template downsampling blurred distinct details.
        distance = np.mean(np.square((reconstructed.astype(np.float32) - patch) / 255))
        if distance <= 0.0008:
            return left, top, left + w, top + h
    return None


def patch_match(image, patch, probabilities):
    box = find_patch(image, patch)
    if box is None:
        return None
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    coverage = []
    for probability in probabilities:
        mh, mw = probability.shape
        sx, sy = mw / image.shape[1], mh / image.shape[0]
        l, t, r, b = round(left*sx), round(top*sy), round(right*sx), round(bottom*sy)
        if r <= l or b <= t:
            return None
        area = probability[t:b, l:r]
        central = area[:max(1, area.shape[0] * 2 // 3),
                       area.shape[1] // 4:max(1, area.shape[1] * 3 // 4)]
        coverage.append(0.50 * float(central.mean()) + 0.50 * float(area.mean()))
    return clear_match(coverage, 0.28, 0.06)


def face_mask_match(probabilities, face, size):
    """Use mask confidence across the centre of an already matched face."""
    height, width = probabilities.shape[1:]
    left, top, right, bottom = face
    dx, dy = (right - left) / 4, (bottom - top) / 4
    region = ((left + dx) * width / size[0], (top + dy) * height / size[1],
              (right - dx) * width / size[0], (bottom - dy) * height / size[1])
    l, t, r, b = clipped_box(region, (width, height))
    if r <= l or b <= t:
        return None
    scores = probabilities[:, t:b, l:r].mean(axis=(1, 2))
    return clear_match(scores, 0.65, 0.16)


class AppearanceMatcher:
    def __init__(self, model_dir):
        weights = ensure_model(model_dir, WEIGHTS_BASE, WEIGHTS_NAME, WEIGHTS_SHA256)
        self.network = cv2.dnn.readNetFromONNX(str(weights))

    def embed(self, images):
        patches = [cv2.resize(np.asarray(image), (128, 256), interpolation=cv2.INTER_LINEAR) for image in images]
        normalized = [(rgb.astype(np.float32) / 255 - MEAN) / STD for rgb in patches]
        self.network.setInput(cv2.dnn.blobFromImages(normalized))
        features = self.network.forward().reshape(len(patches), -1)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)

    def reference(self, image, detector, segmenter):
        faces, _ = detector.reference_embeddings(image)
        face = detector.reference(image) if len(faces) == 1 else ()
        pixels = np.asarray(image)
        patch = pixels.copy() if min(image.size) >= 24 and pixels.std() >= 12 else None
        close_face = bool(face and faces[0][3] - faces[0][1] >= 0.35 * image.height)
        body = None
        # A close headshot supplies face information but little clothing.
        if not close_face:
            boxes, probabilities = segmenter.predict(image)
            masks = probabilities >= 0.50
            try:
                if face:
                    index = select_mask(masks, faces[0], image.size)
                else:
                    areas = np.count_nonzero(masks, axis=(1, 2)).astype(float)
                    if len(masks):
                        areas /= masks.shape[1] * masks.shape[2]
                    index = clear_match(areas, 0.30, 0.18)
            except Skip:
                index = None
            if index is not None:
                box = clipped_box(boxes[index], image.size)
                width, height = box[2] - box[0], box[3] - box[1]
                # Exclude small people in the background and shoulder-only crops.
                if height >= 0.55 * image.height and height >= 1.15 * width and width >= 24:
                    body = self.embed([image.crop(box)])[0]
        if not face and body is None and patch is None:
            raise UnusableReference("No usable reference person / 找不到可用的參考人物")
        return AppearanceReference(face, body, patch, close_face)

    def locate(self, image, detector, references, threshold, predictions):
        boxes, probabilities = predictions
        if not len(boxes):
            raise Skip("No person mask detected / 未偵測到人物遮罩")

        # Partial references can be verified when they are crops from the
        # source image. This does not supply cross-photo identity evidence.
        pixels = np.asarray(image)
        matches = {i for ref in references
                   if (i := patch_match(pixels, ref.patch, probabilities)) is not None}
        if len(matches) == 1:
            return matches.pop(), None, []

        faces = []
        # Close-ups carry stronger face evidence than faces in a body photo.
        face_references = tuple(ref.face for ref in references if ref.close_face)
        if not face_references:
            face_references = tuple(ref.face for ref in references if ref.face)
        if face_references:
            profile = face_references[0] if len(face_references) == 1 else ReferenceSet(face_references)
            try:
                faces, face_index = detector.locate(image, profile, threshold, boxes)
                neighbours = [face for i, face in enumerate(faces) if i != face_index]
                try:
                    selected = select_mask(probabilities >= 0.50, faces[face_index], image.size, bystanders=neighbours)
                except Skip:
                    selected = face_mask_match(probabilities, faces[face_index], image.size)
                    if selected is None:
                        raise
                return selected, faces[face_index], neighbours
            except Skip:
                pass

        bodies = [ref.body for ref in references if ref.body is not None]
        if bodies:
            candidates = [clipped_box(box, image.size) for box in boxes]
            valid = [i for i, (l, t, r, b) in enumerate(candidates) if min(r-l, b-t) >= 8]
            if valid:
                features = self.embed([image.crop(candidates[i]) for i in valid])
                scores = features @ np.stack(bodies).T
                strongest = scores.max(axis=1)
                selected = clear_match(strongest, 0.78, 0.07)
                if selected is None and len(bodies) > 1:
                    paired = np.partition(scores, -2, axis=1)[:, -2]
                    selected = clear_match(paired, 0.71, 0.08)
                if selected is not None:
                    return valid[selected], None, []

        raise Skip("No confident person match / 找不到可信的人物配對")

    def frame(self, image, detector, references, threshold, padding, predictions):
        selected, face, neighbours = self.locate(image, detector, references, threshold, predictions)
        return group_matte(
            image, predictions[1], selected, neighbours, padding, detector=detector, face=face
        )
