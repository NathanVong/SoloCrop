"""Match a face, then select the detected body that contains it."""
import math
import cv2
import dlib
from PIL import ImageOps
import numpy as np


class Skip(ValueError):
    """A photo cannot be cropped confidently."""


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def crop_box(size, faces, target, bodies, padding):
    width, height = size
    head = faces[target]
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    candidates = [i for i, (l, t, r, b) in enumerate(bodies) if l <= cx < r and t <= cy < b]
    if len(candidates) != 1:
        raise Skip("No unique body for the face / 無法將臉孔對應到唯一的人物框")
    index = candidates[0]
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
    # Require a detected neighbour face for each overlapping body.
    neighbours = [f for i, f in enumerate(faces) if i != target]
    for i, other in enumerate(bodies):
        if i == index or not intersects(box, other):
            continue
        if not any(other[0] <= (f[0]+f[2])/2 < other[2] and
                   other[1] <= (f[1]+f[3])/2 < other[3] for f in neighbours):
            raise Skip("Cannot isolate overlapping bodies / 無法分隔重疊人物")
    dx, dy = (r-l)*padding, (b-t)*padding
    l, t, r, b = l-dx, t-dy, r+dx, b+dy
    for f in neighbours:
        if not intersects((l, t, r, b), f):
            continue
        # Trim only as far as needed to exclude this face. This preserves
        # more of the target when a bystander is lower or farther back.
        if f[2] <= head[0]:
            l = max(l, math.ceil(f[2]))
        elif head[2] <= f[0]:
            r = min(r, math.floor(f[0]))
        else:
            raise Skip("Cannot separate faces / 無法分隔重疊臉孔")
    return max(0, math.floor(l)), max(0, math.floor(t)), min(width, math.ceil(r)), min(height, math.ceil(b))


class Detector:
    def __init__(self, paths):
        landmarks, identity, config, weights = paths
        self.faces = dlib.get_frontal_face_detector()
        self.landmarks = dlib.shape_predictor(landmarks)
        self.identity = dlib.face_recognition_model_v1(identity)
        self.people = cv2.dnn.readNetFromCaffe(config, weights)

    def embeddings(self, image):
        scale = min(1, 1600 / max(image.size))
        small = image.resize(tuple(max(1, round(n * scale)) for n in image.size)) if scale < 1 else image
        pixels = np.asarray(small)
        boxes, features = [], []
        for rect in self.faces(pixels, 1):
            shape = self.landmarks(pixels, rect)
            features.append(np.array(self.identity.compute_face_descriptor(pixels, shape)))
            boxes.append(tuple(v / scale for v in (rect.left(), rect.top(), rect.right()+1, rect.bottom()+1)))
        return boxes, features

    def reference(self, image):
        _, vectors = self.embeddings(image)
        if len(vectors) != 1:
            raise ValueError(f"Expected one reference face; detected {len(vectors)} / 參考照須有一張可辨識的臉孔，目前偵測到 {len(vectors)} 張")
        original = vectors[0]
        _, flipped = self.embeddings(ImageOps.mirror(image))
        if len(flipped) == 1 and np.linalg.norm(original - flipped[0]) <= 0.52:
            return (original, (original + flipped[0]) / 2)
        return (original,)

    @staticmethod
    def matching_faces(features, reference, threshold):
        for descriptor in reference:
            matches = [i for i, vec in enumerate(features) if np.linalg.norm(vec-descriptor) <= threshold]
            if matches:
                return matches
        return []

    def crop(self, image, reference, threshold, padding):
        faces, features = self.embeddings(image)
        matches = self.matching_faces(features, reference, threshold)
        if len(matches) != 1:
            raise Skip("No matching face / 沒有相符臉孔" if not matches else "Multiple matching faces / 多張臉孔符合參考照")
        blob = cv2.dnn.blobFromImage(np.asarray(image), 0.007843, (300, 300),
                                     (127.5, 127.5, 127.5), swapRB=True)
        self.people.setInput(blob)
        coords = np.array(image.size * 2)
        bodies = [row[3:7] * coords for row in self.people.forward().reshape(-1, 7)
                  if int(row[1]) == 15 and row[2] >= 0.45]
        return crop_box(image.size, faces, matches[0], bodies, padding)
