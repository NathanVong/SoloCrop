"""Recover a face match with five-point alignment and in-plane rotations."""

from hashlib import blake2b
from pathlib import Path

import cv2
import numpy as np

from .models import ensure_model
from .segmentation import select_mask
from .vision import Skip

SFACE_URL = "https://raw.githubusercontent.com/JOYSON116/FaceRecognitionSystem/79fb082f8f8e35608ea45b2bb3681d5c4f0c0f16/model/"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
# Official OpenCV Zoo model digest. The pinned mirror serves the same bytes.
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


class AlignedFaces:
    def __init__(self, model_dir):
        weights = ensure_model(model_dir, SFACE_URL, SFACE_FILENAME, SFACE_SHA256)
        self.recognizer = cv2.FaceRecognizerSF.create(str(weights), "")
        yunet = Path(__file__).with_name("data") / "face_detection_yunet_2023mar.onnx"
        self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.62, 0.30, 200)
        self._profiles = {}

    def detect(self, pixels, long_side, angle=0):
        height, width = pixels.shape[:2]
        transform = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), angle, 1)
        rotated = cv2.warpAffine(pixels, transform, (width, height), borderMode=cv2.BORDER_REFLECT) if angle else pixels
        scale = long_side / max(width, height)
        size = (max(32, round(width*scale)), max(32, round(height*scale)))
        frame = cv2.cvtColor(cv2.resize(rotated, size), cv2.COLOR_RGB2BGR)
        self.detector.setInputSize(size)
        _, detections = self.detector.detect(frame)
        if detections is None:
            return
        inverse = cv2.invertAffineTransform(transform)
        resize = np.array([width/size[0], height/size[1]])
        for detection in detections:
            left, top, box_width, box_height = detection[:4]
            if min(detection[2:4] * resize) < 11:
                continue
            right, bottom = left + box_width, top + box_height
            corners = np.array([(left, top), (right, top), (left, bottom), (right, bottom)])
            corners = cv2.transform((corners * resize)[None], inverse)[0]
            start, end = corners.min(axis=0), corners.max(axis=0)
            center = (start + end) / 2
            if np.any(center < 0) or np.any(center >= (width, height)):
                continue
            crop = self.recognizer.alignCrop(frame, detection)
            vector = self.recognizer.feature(crop).ravel()
            yield (*start, *end), vector / max(float(np.linalg.norm(vector)), 1e-8)

    def reference(self, pixels):
        # Keep only a digest and the descriptor. A cache keyed by the RGB
        # bytes would retain full-resolution portraits across albums.
        pixels = np.ascontiguousarray(pixels)
        key = pixels.shape, blake2b(pixels, digest_size=16).digest()
        if key not in self._profiles:
            self._profiles[key] = self._principal_face(pixels)
        return self._profiles[key]

    def _principal_face(self, pixels):
        candidates = list(self.detect(pixels, 512))
        if not candidates:
            return None
        # A tight single-face portrait can still include tiny faces at its edge.
        height, width, _ = pixels.shape
        principal = [
            feature for (l, t, r, b), feature in candidates
            if width/4 <= (l+r)/2 <= 3*width/4 and height/4 <= (t+b)/2 <= 3*height/4
            and (r-l)*(b-t) >= 0.10*width*height
        ]
        return principal[0] if len(principal) == 1 else None

    def locate(self, image, patches, probabilities, mask_for_face, *, threshold=0.52, require_pair=False):
        references = [self.reference(p) for p in patches]
        references = [vector for vector in references if vector is not None]
        if not references or (require_pair and len(references) < 2):
            return None
        profiles = np.stack(references)
        pixels = np.asarray(image)
        masks = probabilities >= 0.50
        proposals = {}
        for angle in (0, -30, 30, -60, 60, 180):
            for face, vector in self.detect(pixels, 960, angle):
                scores = profiles @ vector
                score = float(np.max(scores))
                if len(scores) > 1 and np.partition(scores, -2)[-2] < 0.35:
                    continue
                if score < 0.38:
                    continue
                try:
                    index = select_mask(masks, face, image.size)
                except Skip:
                    index = mask_for_face(probabilities, face, image.size)
                if index is None:
                    continue
                if index not in proposals or score > proposals[index][0]:
                    proposals[index] = (score, face)
        ranking = sorted(proposals, key=lambda index: proposals[index][0], reverse=True)
        if not ranking:
            return None
        best, *rest = ranking
        score, face = proposals[best]
        minimum = 0.45 if len(references) > 1 else 0.55
        # A stricter user limit must also tighten the recovery pass.
        minimum += max(0.0, 0.52 - threshold)
        if score >= minimum and (not rest or score - proposals[rest[0]][0] >= 0.08):
            return best, face
        return None
