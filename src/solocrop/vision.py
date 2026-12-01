"""Match a face, then select the detected body that contains it."""
import math
import cv2
import dlib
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
        raise Skip("無法將臉孔對應到唯一的人物框")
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
    raise Skip("人物重疊，矩形裁切會保留其他人")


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

    def crop(self, image, reference, threshold, padding):
        faces, features = self.embeddings(image)
        matches = [i for i, vec in enumerate(features) if np.linalg.norm(vec-reference) <= threshold]
        if len(matches) != 1:
            raise Skip("沒有相符臉孔" if not matches else "多張臉孔符合參考照")
        blob = cv2.dnn.blobFromImage(np.asarray(image), 0.007843, (300, 300),
                                     (127.5, 127.5, 127.5), swapRB=True)
        self.people.setInput(blob)
        coords = np.array(image.size * 2)
        bodies = [row[3:7] * coords for row in self.people.forward().reshape(-1, 7)
                  if int(row[1]) == 15 and row[2] >= 0.45]
        return crop_box(image.size, faces, matches[0], bodies, padding)
