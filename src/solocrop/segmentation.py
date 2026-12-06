"""Isolate the person mask associated with a matched face."""
import math

import cv2
import numpy as np
from PIL import Image

from .models import ensure_model
from .vision import Skip, crop_box

WEIGHTS_BASE = "https://download.pytorch.org/models/"
WEIGHTS_NAME = "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
WEIGHTS_SHA256 = "73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e"


def _face_mask_indices(masks, face, size):
    width, height = size
    x1, y1, x2, y2 = face
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    if 0 <= x < width and 0 <= y < height:
        row = int(y * masks.shape[1] / height)
        col = int(x * masks.shape[2] / width)
        return np.flatnonzero(masks[:, row, col])
    return ()


def _resolve_overlapping_masks(masks, hits, bystanders, size):
    # A bystander's face with a unique mask anchors the pixels to avoid.
    anchors = set()
    for face in bystanders:
        indices = _face_mask_indices(masks, face, size)
        if len(indices) == 1 and indices[0] not in hits:
            anchors.add(indices[0])
    if not anchors:
        return None

    other_people = np.any(masks[sorted(anchors)], axis=0)
    candidates = masks[hits]
    areas = np.count_nonzero(candidates, axis=(1, 2))
    spill = np.count_nonzero(candidates & other_people, axis=(1, 2)) / areas
    ranking = np.argsort(spill)
    best, second = ranking[:2]
    if spill[best] > 0.05 or spill[second] - spill[best] < 0.15:
        return None

    # Resolve duplicate proposals only. A small fragment of the target is
    # unlikely to preserve the body even if it avoids the bystander.
    shared = np.count_nonzero(candidates & candidates[best], axis=(1, 2))
    if np.all(2 * shared > np.maximum(areas, areas[best])):
        return hits[best]
    return None


def _clearest_face_mask(masks, hits, face, size):
    # A single shared pixel is weak evidence. Compare the inner face region
    # when two masks touch the same face centre.
    x, y, r, b = face
    dx, dy = (r-x)*0.15, (b-y)*0.15
    height, width = masks.shape[1:]
    sx, sy = width/size[0], height/size[1]
    left, top = max(0, int((x+dx)*sx)), max(0, int((y+dy)*sy))
    right, bottom = min(width, math.ceil((r-dx)*sx)), min(height, math.ceil((b-dy)*sy))
    if right-left < 4 or bottom-top < 4:
        return None
    coverage = masks[hits, top:bottom, left:right].mean(axis=(1, 2))
    best, second = np.argsort(coverage)[-2:][::-1]
    if coverage[best] >= 0.90 and coverage[best] - coverage[second] >= 0.20:
        return hits[best]
    return None


def select_mask(masks, face, size, *, bystanders=()):
    """Return the index of the mask associated with the matched face."""
    if len(masks):
        hits = _face_mask_indices(masks, face, size)
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            selected = _resolve_overlapping_masks(masks, hits, bystanders, size)
            if selected is None:
                selected = _clearest_face_mask(masks, hits, face, size)
            if selected is not None:
                return selected
    raise Skip("No unique person mask for the matched face / 找不到與目標臉孔相符的唯一人物遮罩")


def refine_mask(probabilities, selected):
    target = probabilities[selected]
    core = target >= 0.50
    # Recover uncertain borders such as shoes and hands only where another
    # detected person does not claim the pixels.
    others = np.arange(len(probabilities)) != selected
    claimed = np.any(probabilities[others] >= 0.30, axis=0)
    relaxed = core | ((target >= 0.35) & ~claimed)
    if np.array_equal(core, relaxed):
        return core
    _, components = cv2.connectedComponents(relaxed.astype(np.uint8))
    return np.isin(components, np.unique(components[core]))


def matched_matte(image, detector, reference, threshold, predictions):
    boxes, probabilities = predictions
    if not len(probabilities):
        raise Skip("No person mask detected / 未偵測到人物遮罩")
    faces, target = detector.locate(image, reference, threshold, boxes)
    bystanders = (face for i, face in enumerate(faces) if i != target)
    selected = select_mask(probabilities >= 0.50, faces[target], image.size, bystanders=bystanders)
    matte = Image.fromarray(refine_mask(probabilities, selected).astype(np.uint8) * 255)
    return matte.resize(image.size, Image.Resampling.NEAREST)


def render_cutout(image, matte, padding):
    bounds = padded_bounds(matte.getbbox(), image.size, padding)
    return render_frame(image, matte, bounds)


def padded_bounds(bounds, size, padding):
    if bounds is None:
        raise Skip("Empty person mask / 人物遮罩沒有可用像素")
    l, t, r, b = bounds
    dx, dy = math.ceil((r-l) * padding), math.ceil((b-t) * padding)
    return max(0, l-dx), max(0, t-dy), min(size[0], r+dx), min(size[1], b+dy)


def render_frame(image, matte, bounds):
    patch = image.crop(bounds)
    result = Image.new("RGBA", patch.size)
    # Drop excluded RGB pixels as well as their alpha values.
    result.paste(patch, (0, 0), matte.crop(bounds))
    return result


def group_matte(image, probabilities, index, neighbours, padding, *, detector=None, face=None):
    subject = refine_mask(probabilities, index)
    foreign = np.zeros_like(subject)
    for i, probability in enumerate(probabilities):
        if i != index:
            foreign |= probability >= 0.35
    foreign &= ~subject
    alpha = Image.fromarray((~foreign).astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
    for face in neighbours:
        alpha.paste(0, tuple(map(int, face)))
    silhouette = Image.fromarray(subject).resize(image.size, Image.Resampling.NEAREST)
    frame = padded_bounds(silhouette.getbbox(), image.size, padding)
    if face is None:
        return frame, alpha
    try:
        body = crop_box(image.size, [face, *neighbours], 0, detector.body_boxes(image), padding)
    except Skip:
        return frame, alpha
    return (min(frame[0], body[0]), min(frame[1], body[1]),
            max(frame[2], body[2]), max(frame[3], body[3])), alpha


class Segmenter:
    def __init__(self, model_dir):
        try:
            import torch
            from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
            from torchvision.transforms.functional import pil_to_tensor
        except ImportError as err:
            raise RuntimeError(
                "Group crops and cutouts need the optional dependencies. Install solocrop-cli[cutout]. "
                "/ 合照裁切和透明去背需要額外套件，請安裝 solocrop-cli[cutout]。"
            ) from err

        self.torch = torch
        self.to_tensor = pil_to_tensor
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        weights = ensure_model(model_dir, WEIGHTS_BASE, WEIGHTS_NAME, WEIGHTS_SHA256)
        self.model = maskrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, min_size=512, max_size=860,
            box_score_thresh=0.40, box_detections_per_img=40,
        )
        self.model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.model.eval()

    def predict(self, image):
        frame = image.copy()
        frame.thumbnail((860, 860), Image.Resampling.LANCZOS)
        with self.torch.inference_mode():
            predictions = self.model([self.to_tensor(frame).float() / 255])[0]
        people = predictions["labels"] == 1
        boxes = predictions["boxes"][people].numpy()
        sx, sy = image.width / frame.width, image.height / frame.height
        boxes *= np.array([sx, sy, sx, sy], dtype=boxes.dtype)
        masks = predictions["masks"][people, 0].numpy()
        return boxes, masks

    def group_frame(self, image, detector, reference, threshold, padding, predictions=None):
        """Frame the visible subject and remove neighbouring people from the scene."""
        boxes, probabilities = self.predict(image) if predictions is None else predictions
        faces, target = detector.locate(image, reference, threshold, boxes)
        neighbours = [face for i, face in enumerate(faces) if i != target]
        index = select_mask(probabilities >= 0.50, faces[target], image.size, bystanders=neighbours)
        return group_matte(image, probabilities, index, neighbours, padding, detector=detector, face=faces[target])

    def cutout(self, image, detector, reference, threshold, padding):
        matte = matched_matte(image, detector, reference, threshold, self.predict(image))
        return render_cutout(image, matte, padding)

    def refine_person(self, image, probabilities, index):
        """Re-evaluate a person's mask from a tighter view of the same image."""
        original = probabilities[index]
        core = original >= 0.50
        area = np.count_nonzero(core)
        if not area:
            return None
        height, width = original.shape
        bounds = Image.fromarray(core).getbbox()
        x, y, r, b = bounds
        # Skip the second pass when one confident subject already fills the photo.
        if area >= 0.55 * width * height:
            return None
        nearby = np.zeros_like(core)
        for j, prob in enumerate(probabilities):
            if j != index:
                nearby |= prob >= 0.55
        crowded = np.count_nonzero(nearby & core) >= 0.04 * area
        # Horizontal subjects may be partly missed when the full image is
        # downsampled. Give their arms and legs room in the second view.
        horizontal = r - x > 1.25 * (b - y)
        if not crowded and not horizontal:
            return None
        refined = []
        for margin in (0.15, 0.35):
            left, top, right, bottom = padded_bounds(bounds, (width, height), margin)
            patch = (math.floor(left * image.width / width), math.floor(top * image.height / height),
                     math.ceil(right * image.width / width), math.ceil(bottom * image.height / height))
            if (right-left) * (bottom-top) >= 0.80 * width * height:
                continue
            _, proposals = self.predict(image.crop(patch))
            candidates = []
            old = core[top:bottom, left:right]
            rivals = nearby[top:bottom, left:right]
            for new in proposals:
                new = cv2.resize(new, (right-left, bottom-top), interpolation=cv2.INTER_LINEAR)
                mask = new >= 0.50
                common = np.count_nonzero(mask & old)
                if common < 0.50 * area:
                    continue
                coverage = common / max(1, np.count_nonzero(mask | old))
                if coverage < 0.52:
                    continue
                contamination = np.count_nonzero(mask & rivals & ~old) / max(1, np.count_nonzero(mask))
                if contamination > 0.15:
                    continue
                candidates.append((coverage - contamination, new))
            if candidates:
                full = np.zeros_like(original)
                full[top:bottom, left:right] = max(candidates, key=lambda entry: entry[0])[1]
                refined.append(full)
        if not refined:
            return None
        # Agreement between close views preserves boundaries and recovers limbs.
        close = np.mean(refined, axis=0)
        if not crowded:
            return np.maximum.reduce([original, *refined])
        return 0.30 * original + 0.70 * close
