"""Face and person appearance matching for segmented album photos."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image

from .models import ensure_model
from .segmentation import group_matte, padded_bounds, refine_mask, select_mask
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
    colors: np.ndarray | None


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


def overlapping_proposals(probabilities, index):
    """Identify high-containment proposals, such as a torso and its whole body."""
    cores = probabilities >= 0.50
    areas = np.count_nonzero(cores, axis=(1, 2))
    shared = np.count_nonzero(cores & cores[index], axis=(1, 2))
    smaller = np.minimum(areas, areas[index])
    larger = np.maximum(areas, areas[index])
    return (smaller > 0) & (shared >= 0.85 * smaller) & (larger <= 3 * smaller)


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


def whole_face_proposal(probabilities, face, size):
    """Resolve face-centre ambiguity only when the masks are near duplicates."""
    height, width = probabilities.shape[1:]
    x = int((face[0] + face[2]) * width / (2 * size[0]))
    y = int((face[1] + face[3]) * height / (2 * size[1]))
    if not (0 <= x < width and 0 <= y < height):
        return None
    hits = np.flatnonzero(probabilities[:, y, x] >= 0.70)
    if len(hits) < 2:
        return None
    largest = hits[np.argmax(np.count_nonzero(probabilities[hits] >= 0.5, axis=(1, 2)))]
    return int(largest) if overlapping_proposals(probabilities, largest)[hits].all() else None


def contradicts_face(image, detector, references, probabilities, selected):
    faces, features = detector.reference_embeddings(image)
    # One usable face reference can show an unrepresentative pose.
    minimum_disagreement = 0.72 if len(references) == 1 else 0.62
    for face, feature in zip(faces, features):
        if min(face[2] - face[0], face[3] - face[1]) < 26:
            continue
        if face_mask_match(probabilities, face, image.size) != selected:
            continue
        distance = min(np.linalg.norm(feature - descriptor) for photo in references for descriptor in photo)
        if distance >= minimum_disagreement:
            return True
    return False


def masked_appearance(image, box, probability):
    left, top, right, bottom = box
    foreground = cv2.resize(probability, image.size, interpolation=cv2.INTER_LINEAR) >= 0.5
    foreground = foreground[top:bottom, left:right]
    patch = np.asarray(image.crop(box))
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)
    bins = cv2.calcHist([lab], [0, 1, 2], foreground.astype(np.uint8), [8, 8, 8], [0, 256] * 3)
    colors = np.sqrt(bins.ravel() / max(float(bins.sum()), 1))
    clean = Image.fromarray(np.where(foreground[..., None], patch, np.uint8(127)))
    return clean, colors


def appearance_matte(image, probabilities, index, padding, *, subject=None):
    """Keep pixels owned by the matched person after checking competing masks."""
    original = subject is None
    subject = probabilities[index] if original else subject
    competitor = np.zeros_like(subject)
    for i, candidate in enumerate(probabilities):
        if i != index:
            np.maximum(competitor, candidate, out=competitor)
    owned = refine_mask(probabilities, index) if original else subject >= 0.35
    if original:
        core = subject >= 0.50
        pressure = np.count_nonzero(core & (competitor >= 0.55)) / max(1, np.count_nonzero(core))
        if 0.15 <= pressure <= 0.50:
            # In partial overlaps, keep only confident subject pixels.
            # Low-confidence parts of the same proposal can trail onto clothing.
            owned &= subject >= 0.45
    owned &= (competitor < 0.35) | (subject + 0.12 >= competitor)
    matte = Image.fromarray(owned.astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
    return padded_bounds(matte.getbbox(), image.size, padding), matte


class AppearanceMatcher:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.aligned_faces = None
        weights = ensure_model(model_dir, WEIGHTS_BASE, WEIGHTS_NAME, WEIGHTS_SHA256)
        self.network = cv2.dnn.readNetFromONNX(str(weights))

    def embed(self, images):
        patches = [cv2.resize(np.asarray(image), (128, 256), interpolation=cv2.INTER_LINEAR) for image in images]
        normalized = [(rgb.astype(np.float32) / 255 - MEAN) / STD for rgb in patches]
        batches = []
        for start in range(0, len(normalized), 12):
            batch = normalized[start:start+12]
            self.network.setInput(cv2.dnn.blobFromImages(batch))
            batches.append(self.network.forward().reshape(len(batch), -1))
        features = np.concatenate(batches)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)

    def reference(self, image, detector, segmenter):
        faces, _ = detector.reference_embeddings(image)
        face = detector.reference(image) if len(faces) == 1 else ()
        pixels = np.asarray(image)
        patch = pixels.copy() if min(image.size) >= 24 and pixels.std() >= 12 else None
        close_face = bool(face and faces[0][3] - faces[0][1] >= 0.35 * image.height)
        body = colors = None
        if not close_face:
            boxes, probabilities = segmenter.predict(image)
            if len(boxes):
                masks = probabilities >= 0.50
                height, width = masks.shape[1:]
                center = masks[:, height//5:height-height//5, width//4:width-width//4]
                coverage = 0.65 * masks.mean(axis=(1, 2)) + 0.35 * center.mean(axis=(1, 2))
                index = clear_match(coverage, 0.30, 0.12)
                if index is None and face:
                    try:
                        index = select_mask(masks, faces[0], image.size)
                    except Skip:
                        pass
                if index is not None:
                    box = clipped_box(boxes[index], image.size)
                    left, top, right, bottom = box
                    # Horizontal poses also provide usable body appearances.
                    if (bottom-top >= 0.55*image.height and right-left >= 24
                            and float(masks[index].mean()) >= 0.22):
                        clean, colors = masked_appearance(image, box, probabilities[index])
                        body = self.embed([image.crop(box), clean])
                        if face and face_mask_match(probabilities, faces[0], image.size) != index:
                            face = ()
        if not face and body is None and patch is None:
            raise UnusableReference("No usable reference person / 找不到可用的參考人物")
        return AppearanceReference(face, body, patch, close_face, colors)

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

        # Close-ups carry stronger face evidence than faces in a body photo.
        face_references = tuple(ref.face for ref in references if ref.close_face)
        faces = []
        reliable_face = bool(face_references)
        if not face_references:
            face_references = tuple(ref.face for ref in references if ref.face)
        if face_references:
            profile = face_references[0] if len(face_references) == 1 else ReferenceSet(face_references)
            try:
                face_limit = 0.48 if len(face_references) > 1 else 0.43
                face_threshold = threshold if reliable_face else min(threshold, face_limit)
                faces, face_index = detector.locate(image, profile, face_threshold, boxes)
                neighbours = [face for i, face in enumerate(faces) if i != face_index]
                try:
                    selected = select_mask(probabilities >= 0.50, faces[face_index], image.size, bystanders=neighbours)
                except Skip:
                    selected = face_mask_match(probabilities, faces[face_index], image.size)
                    if selected is None:
                        selected = whole_face_proposal(probabilities, faces[face_index], image.size)
                    if selected is None:
                        raise
                return selected, faces[face_index], neighbours
            except Skip:
                pass

        portraits = [ref.patch for ref in references if ref.close_face and ref.patch is not None]
        if len(portraits) >= 2:
            from .sface import AlignedFaces

            if self.aligned_faces is None:
                self.aligned_faces = AlignedFaces(self.model_dir)
            recovery = self.aligned_faces.locate(image, portraits, probabilities, face_mask_match)
            if recovery is not None:
                index, face = recovery
                neighbours = [other for other in faces if face_mask_match(probabilities, other, image.size) != index]
                return index, face, neighbours

        bodies = [ref for ref in references if ref.body is not None]
        if bodies:
            candidates = [clipped_box(box, image.size) for box in boxes]
            valid = [i for i, (l, t, r, b) in enumerate(candidates) if min(r-l, b-t) >= 12]
            if valid:
                selected = self.match_bodies(image, probabilities, candidates, valid, bodies)
                if selected is not None:
                    if face_references and contradicts_face(image, detector, face_references, probabilities, selected):
                        raise Skip("Body match conflicts with face / 全身外觀比對與臉孔比對結果不符")
                    return selected, None, None

        raise Skip("No confident person match / 找不到可信的人物配對")

    def match_bodies(self, image, probabilities, boxes, valid, references):
        crops, colors = [], []
        for i in valid:
            photo = image.crop(boxes[i])
            clean, hist = masked_appearance(image, boxes[i], probabilities[i])
            crops.extend((photo, clean, photo.transpose(Image.Transpose.ROTATE_180)))
            colors.append(hist)
        features = self.embed(crops).reshape(len(valid), 3, -1)
        profiles = np.stack([ref.body for ref in references])
        plain = features[:, 0] @ profiles[:, 0].T
        silhouette = features[:, 1] @ profiles[:, 1].T
        rotated = features[:, 2] @ profiles[:, 0].T
        learned = np.maximum.reduce((plain, silhouette, rotated - 0.03))
        chromatic = np.stack(colors) @ np.stack([ref.colors for ref in references]).T
        fused = 0.55 * learned + 0.45 * chromatic
        strongest = np.where((chromatic >= 0.80) & (learned >= 0.49), fused, 0).max(axis=1)
        selected = clear_match(strongest, 0.70, 0.035)
        if selected is None:
            selected = clear_match(plain.max(axis=1), 0.83, 0.08)
        return valid[selected] if selected is not None else None

    def frame(self, image, detector, references, threshold, padding, predictions, *, segmenter=None):
        selected, face, neighbours = self.locate(image, detector, references, threshold, predictions)
        probabilities = predictions[1]
        if neighbours is None or face is not None:
            related = overlapping_proposals(probabilities, selected)
            if np.count_nonzero(related) > 1:
                indices = np.flatnonzero(related)
                areas = np.count_nonzero(probabilities[indices] >= 0.50, axis=(1, 2))
                largest = indices[np.argmax(areas)]
                if face is None:
                    # The larger proposal can link separate upper and lower
                    # body fragments that have little overlap with each other.
                    related |= overlapping_proposals(probabilities, largest)
                others = probabilities[~related]
                subject = np.max(probabilities[related], axis=0)
                # Parts that agree only weakly across duplicate proposals are a
                # common source of spill into the neighbouring subject.
                subject[subject < 0.45] = 0
                merged = np.concatenate((subject[None], others))
                if face is None:
                    return appearance_matte(image, merged, 0, padding)
                return group_matte(image, merged, 0, neighbours, padding, detector=detector, face=face)
        if segmenter is not None and face is not None:
            refined = segmenter.refine_person(image, probabilities, selected)
            if refined is not None:
                try:
                    frame, matte = appearance_matte(image, probabilities, selected, padding, subject=refined)
                except Skip:
                    pass
                else:
                    x = int((face[0] + face[2]) / 2)
                    y = int((face[1] + face[3]) / 2)
                    if 0 <= x < image.width and 0 <= y < image.height and matte.getpixel((x, y)):
                        return frame, matte
        if neighbours is None:
            return appearance_matte(image, probabilities, selected, padding)
        return group_matte(
            image, probabilities, selected, neighbours, padding, detector=detector, face=face
        )
