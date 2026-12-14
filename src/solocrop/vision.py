"""Match a face, then select the detected body that contains it."""
import math
from dataclasses import dataclass
from pathlib import Path
import cv2
import dlib
from PIL import Image, ImageOps
import numpy as np


class Skip(ValueError):
    """A photo cannot be cropped confidently."""


class UnusableReference(ValueError):
    """A reference photo has zero or multiple detected faces."""


@dataclass(frozen=True)
class ReferenceSet:
    """Embeddings grouped by physical reference photo."""

    photos: tuple[tuple[np.ndarray, ...], ...]


def resolve_matches(distances, threshold):
    matches = [i for i, distance in enumerate(distances) if distance <= threshold]
    if len(matches) > 1:
        first, second = sorted(matches, key=distances.__getitem__)[:2]
        # Require both a close match and a clear lead in a crowded frame.
        if distances[first] < min(0.40, threshold * 0.8) and distances[second] - distances[first] >= 0.10:
            return [first]
    return matches


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def face_offset(face, body):
    """Distance to the upper-centre of a body, in box-relative coordinates."""
    l, t, r, b = body
    x, y = (face[0]+face[2])/2, (face[1]+face[3])/2
    if not (l <= x < r and t <= y < b):
        return math.inf
    return math.hypot((x-l)/(r-l) - 0.5, (y-t)/(b-t) - 0.15)


def associated_body(faces, target, bodies):
    ranked = sorted((face_offset(faces[target], box), i) for i, box in enumerate(bodies))
    candidates = [(cost, i) for cost, i in ranked if math.isfinite(cost)]
    if len(candidates) == 1:
        return candidates[0][1]
    if candidates:
        cost, i = candidates[0]
        # Resolve overlapping boxes only when face and body favour each other.
        alternative = min((face_offset(face, bodies[i]) for j, face in enumerate(faces)
                           if j != target), default=math.inf)
        if cost + 0.10 < min(candidates[1][0], alternative):
            return i
    raise Skip("No unique body for the face / 無法將臉孔對應到唯一的人物框")


def alternate_crop(frame, body, head, neighbours, *, blockers=()):
    """Find a crop that keeps the target's face and most of their body box."""
    left, top, right, bottom = frame
    body_l, body_t, body_r, body_b = body
    min_height = 0.8 * (body_b - body_t)
    min_width = 0.6 * (body_r - body_l)
    # Without a neighbouring face to guide separation, accept only a small
    # adjustment that removes the entire neighbouring detection.
    min_area = 0.9 * (body_r - body_l) * (body_b - body_t) if blockers else 0
    neighbours = [face for face in neighbours if intersects(frame, face)]
    # Try to exclude whole face detections first. Detectors often include
    # some background, so fall back to excluding each face's central region.
    for inset in (0, 0.2):
        obstacles = list(blockers)
        for x1, y1, x2, y2 in neighbours:
            dx, dy = inset * (x2 - x1), inset * (y2 - y1)
            obstacles.append((x1 + dx, y1 + dy, x2 - dx, y2 - dy))

        tops = [top] + [math.ceil(y2) for _, _, _, y2 in obstacles if top < y2 <= head[1]]
        bottoms = [bottom] + [math.floor(y1) for _, y1, _, _ in obstacles if head[3] <= y1 < bottom]
        best, best_area = None, 0
        for t in tops:
            for b in bottoms:
                kept_h = min(b, body_b) - max(t, body_t)
                if kept_h < min_height:
                    continue
                l, r = left, right
                for x1, y1, x2, y2 in obstacles:
                    if y2 <= t or b <= y1:
                        continue
                    if x2 <= head[0]:
                        l = max(l, math.ceil(x2))
                    elif head[2] <= x1:
                        r = min(r, math.floor(x1))
                    else:
                        break
                else:
                    kept_w = min(r, body_r) - max(l, body_l)
                    area = kept_w * kept_h
                    if kept_w >= min_width and area >= min_area and area > best_area:
                        best, best_area = (l, t, r, b), area
        if best is not None:
            return best
    return None


def crop_box(size, faces, target, bodies, padding):
    width, height = size
    head = faces[target]
    index = associated_body(faces, target, bodies)
    l, t, r, b = bodies[index]
    l, t, r, b = min(l, head[0]), min(t, head[1]), max(r, head[2]), max(b, head[3])
    others = [box for i, box in enumerate(bodies) if i != index]
    others.extend(box for i, box in enumerate(faces) if i != target)
    # Try the requested margin first. A tight crop may still exclude a neighbour.
    for margin in (padding, 0):
        dx, dy = (r - l) * margin, (b - t) * margin
        box = (max(0, math.floor(l-dx)), max(0, math.floor(t-dy)),
               min(width, math.ceil(r+dx)), min(height, math.ceil(b+dy)))
        if not any(intersects(box, other) for other in others):
            return box
    # Keep the entire box out of the crop when a neighbouring body
    # has no detected face to indicate where it can be separated.
    neighbours = [f for i, f in enumerate(faces) if i != target]
    blockers = [
        other for i, other in enumerate(bodies)
        if i != index and intersects(box, other)
        and not any(other[0] <= (f[0]+f[2])/2 < other[2]
                    and other[1] <= (f[1]+f[3])/2 < other[3] for f in neighbours)
    ]
    dx, dy = (r-l)*padding, (b-t)*padding
    l, t, r, b = l-dx, t-dy, r+dx, b+dy
    frame = (max(0, math.floor(l)), max(0, math.floor(t)),
             min(width, math.ceil(r)), min(height, math.ceil(b)))
    body = (max(0, bodies[index][0]), max(0, bodies[index][1]),
            min(width, bodies[index][2]), min(height, bodies[index][3]))
    if blockers:
        alternative = alternate_crop(frame, body, head, neighbours, blockers=blockers)
        if alternative is not None:
            return alternative
        raise Skip("Cannot isolate overlapping bodies / 無法分隔重疊人物")
    for f in neighbours:
        if not intersects((l, t, r, b), f):
            continue
        # Trim only as far as needed to exclude this face. This preserves
        # more of the target when a bystander is lower or farther back.
        if f[2] <= head[0]:
            l = max(l, math.ceil(f[2]))
        elif head[2] <= f[0]:
            r = min(r, math.floor(f[0]))
        elif f[3] <= head[1]:
            t = max(t, math.ceil(f[3]))
        elif head[3] <= f[1]:
            b = min(b, math.floor(f[1]))
        else:
            break
    else:
        body_top, body_bottom = body[1], body[3]
        if min(b, body_bottom) - max(t, body_top) >= 0.8 * (body_bottom - body_top):
            return (max(0, math.floor(l)), max(0, math.floor(t)),
                    min(width, math.ceil(r)), min(height, math.ceil(b)))
    alternative = alternate_crop(frame, body, head, neighbours)
    if alternative is None:
        raise Skip("Cannot separate faces while retaining the body / 無法在保留身體的同時分隔臉孔")
    return alternative


class Detector:
    def __init__(self, paths):
        landmarks, identity, *body = paths
        self.faces = dlib.get_frontal_face_detector()
        self.landmarks = dlib.shape_predictor(landmarks)
        self.identity = dlib.face_recognition_model_v1(identity)
        self.people = cv2.dnn.readNetFromCaffe(*body) if body else None
        self.yunet = None

    def embeddings(self, image):
        scale = min(1, 1600 / max(image.size))
        small = image.resize(tuple(max(1, round(n * scale)) for n in image.size)) if scale < 1 else image
        pixels = np.asarray(small)
        rectangles = self.faces(pixels, 1)
        boxes = [tuple(v / scale for v in (rect.left(), rect.top(), rect.right()+1, rect.bottom()+1))
                 for rect in rectangles]
        return boxes, self._describe_faces(pixels, rectangles)

    def _describe_faces(self, pixels, rectangles):
        return [np.array(self.identity.compute_face_descriptor(pixels, self.landmarks(pixels, rect)))
                for rect in rectangles]

    def _yunet_embeddings(self, image):
        if self.yunet is None:
            model = Path(__file__).with_name("data") / "face_detection_yunet_2023mar.onnx"
            self.yunet = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.8)
        scale = min(2, 960 / max(image.size))
        frame = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.LANCZOS)
        pixels = np.asarray(frame)
        # YuNet's network needs at least 32 pixels on each side.
        bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        bgr = cv2.copyMakeBorder(bgr, 0, max(0, 32-frame.height), 0, max(0, 32-frame.width),
                                 cv2.BORDER_CONSTANT)
        self.yunet.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, detections = self.yunet.detect(bgr)
        boxes, rectangles = [], []
        if detections is not None:
            sx, sy = image.width / frame.width, image.height / frame.height
            for x, y, w, h in detections[:, :4]:
                if (min(w, h) < 18 or min(w*sx, h*sy) < 12
                        or not (0 <= x+w/2 < frame.width and 0 <= y+h/2 < frame.height)):
                    continue
                rectangles.append(dlib.rectangle(round(x), round(y), round(x+w), round(y+h)))
                boxes.append((x*sx, y*sy, (x+w)*sx, (y+h)*sy))
        return boxes, self._describe_faces(pixels, rectangles)

    def reference_embeddings(self, image):
        boxes, features = self.embeddings(image)
        return (boxes, features) if boxes else self._yunet_embeddings(image)

    def reference(self, image, *, vectors=None):
        if vectors is None:
            _, vectors = self.reference_embeddings(image)
        if len(vectors) != 1:
            raise UnusableReference(f"Expected one reference face; detected {len(vectors)} / 參考照須有一張可辨識的臉孔，目前偵測到 {len(vectors)} 張")
        original = vectors[0]
        _, flipped = self.reference_embeddings(ImageOps.mirror(image))
        if len(flipped) == 1 and np.linalg.norm(original - flipped[0]) <= 0.52:
            return (original, (original + flipped[0]) / 2)
        return (original,)

    @staticmethod
    def matching_faces(features, reference, threshold):
        if isinstance(reference, ReferenceSet):
            if not features:
                return []
            distances = [
                [min(np.linalg.norm(vector - descriptor) for descriptor in photo)
                 for vector in features]
                for photo in reference.photos
            ]
            nearest = np.partition(distances, 1, axis=0)[:2]
            # Use two independent photos so one unusually close reference
            # cannot carry a marginal match on its own.
            scores = nearest.mean(axis=0)
            return resolve_matches(scores, threshold)

        for descriptor in reference:
            distances = [np.linalg.norm(vec - descriptor) for vec in features]
            matches = resolve_matches(distances, threshold)
            if matches:
                return matches
        return []

    def body_boxes(self, image):
        blob = cv2.dnn.blobFromImage(np.asarray(image), 0.007843, (300, 300),
                                     (127.5, 127.5, 127.5), swapRB=True)
        self.people.setInput(blob)
        coords = np.array(image.size * 2)
        return [row[3:7] * coords for row in self.people.forward().reshape(-1, 7)
                  if int(row[1]) == 15 and row[2] >= 0.45]

    def recover_small_faces(self, image, bodies, faces, features, *, embed=None):
        # A person proposal limits the cost of a second, higher-resolution pass.
        embed = embed or self.embeddings
        for left, top, right, bottom in bodies:
            w, h = right - left, bottom - top
            l = max(0, math.floor(left - 0.1*w))
            t = max(0, math.floor(top - 0.1*h))
            r = min(image.width, math.ceil(right + 0.1*w))
            b = min(image.height, math.ceil(top + 0.55*h))
            if r <= l or b <= t:
                continue
            scale = min(3.0, 480 / max(r-l, b-t))
            if scale <= 1:
                continue
            patch = image.crop((l, t, r, b)).resize((round((r-l)*scale), round((b-t)*scale)))
            sx, sy = (r-l)/patch.width, (b-t)/patch.height
            boxes, vectors = embed(patch)
            for (x1, y1, x2, y2), vector in zip(boxes, vectors):
                face = (l+x1*sx, t+y1*sy, l+x2*sx, t+y2*sy)
                cx, cy = (face[0]+face[2])/2, (face[1]+face[3])/2
                if not (left <= cx < right and top <= cy < bottom):
                    continue
                if any(x <= cx < xx and y <= cy < yy for x, y, xx, yy in faces):
                    continue
                faces.append(face)
                features.append(vector)

    def locate(self, image, reference, threshold, bodies):
        faces, features = self.embeddings(image)
        matches = self.matching_faces(features, reference, threshold)
        if not matches:
            neural_faces, neural_features = self._yunet_embeddings(image)
            neural_matches = self.matching_faces(neural_features, reference, threshold)
            strong = self.matching_faces(neural_features, reference, min(threshold, 0.40))
            if len(strong) == 1 and strong == neural_matches:
                return neural_faces, strong[0]
            self.recover_small_faces(image, bodies, faces, features)
            matches = self.matching_faces(features, reference, threshold)
            if not matches:
                if not neural_matches:
                    self.recover_small_faces(image, bodies, neural_faces, neural_features, embed=self._yunet_embeddings)
                    # Descriptors from enlarged small faces are more prone to false matches.
                    neural_matches = self.matching_faces(neural_features, reference, min(threshold, 0.45))
                faces, matches = neural_faces, neural_matches
        if len(matches) != 1:
            raise Skip("No matching face / 沒有相符臉孔" if not matches else "Multiple matching faces / 多張臉孔符合參考照")
        return faces, matches[0]

    def crop(self, image, reference, threshold, padding):
        bodies = self.body_boxes(image)
        faces, target = self.locate(image, reference, threshold, bodies)
        return crop_box(image.size, faces, target, bodies, padding)
