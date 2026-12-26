"""Face and person appearance matching for segmented album photos."""
from dataclasses import dataclass
import math
import os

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
    face_size: float = 0
    texture: tuple | None = None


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


def usable_patch(pixels):
    # Measure spatial detail independently of the colour of the background.
    return min(pixels.shape[:2]) >= 12 and cv2.meanStdDev(pixels)[1].mean() >= 12


def find_patch(image, patch, preview=None):
    """Locate an unchanged crop, including common resizes of a saved crop."""
    if patch is None:
        return None
    height, width = patch.shape[:2]
    for factor in (1, 0.5, 2):
        w, h = round(width * factor), round(height * factor)
        if min(w, h) < 6 or w > image.shape[1] or h > image.shape[0]:
            continue
        # First rule out unrelated photos at low resolution. The preview
        # only rejects candidates. Coordinates, uniqueness and the final
        # pixel comparison are always computed at full resolution.
        if preview is not None and min(w, h) >= 48:
            size = (round(w * preview.shape[1] / image.shape[1]), round(h * preview.shape[0] / image.shape[0]))
            reduced = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
            if cv2.matchTemplate(preview, reduced, cv2.TM_SQDIFF_NORMED).min() > 0.12:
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
        if min(w, h) < 16:
            # A tiny piece of a photo is unsafe for approximate matching.
            # Require a unique, textured, pixel-exact round trip instead.
            if not usable_patch(patch) or float(errors.min()) < 0.02:
                continue
            rebuilt = Image.fromarray(original).resize((width, height), Image.Resampling.BICUBIC)
            if np.array_equal(rebuilt, patch):
                return left, top, left + w, top + h
            continue
        reconstructed = cv2.resize(original, (width, height), interpolation=cv2.INTER_CUBIC)
        # Verify the pixels after undoing the change in scale. This rejects
        # false matches where template downsampling blurred distinct details.
        distance = np.mean(np.square((reconstructed.astype(np.float32) - patch) / 255))
        if distance <= 0.0008:
            return left, top, left + w, top + h
    return None


def patch_match(image, patch, probabilities, preview=None):
    return mask_for_patch(image, find_patch(image, patch, preview), probabilities)


def mask_for_patch(image, box, probabilities):
    if box is None or not len(probabilities):
        return None
    left, top, right, bottom = box
    mh, mw = probabilities.shape[1:]
    sx, sy = mw / image.shape[1], mh / image.shape[0]
    l, t, r, b = round(left*sx), round(top*sy), round(right*sx), round(bottom*sy)
    if r <= l or b <= t:
        return None
    area = probabilities[:, t:b, l:r]
    height, width = area.shape[1:]
    central = area[:, :max(1, height * 2 // 3), width // 4:max(1, width * 3 // 4)]
    coverage = 0.50 * (central.mean(axis=(1, 2)) + area.mean(axis=(1, 2)))
    match = clear_match(coverage, 0.28, 0.06)
    if match is not None or coverage.max() < 0.28:
        return match

    # Two people may both fill the centre of an upper-body crop. Only use
    # its outer edges to break a tie when one silhouette fits the crop well.
    alignment = np.zeros(len(coverage))
    for i in np.flatnonzero(coverage >= max(0.28, coverage.max() - 0.06)):
        bounds = Image.fromarray(probabilities[i] >= 0.5).getbbox()
        if bounds is None:
            continue
        x, y, end, _ = bounds
        if abs(y-t) <= 0.2 * (b-t):
            alignment[i] = max(0, min(end, r) - max(x, l)) / (max(end, r) - min(x, l))
    return clear_match(alignment, 0.75, 0.12)


def source_matches(image, references, probabilities):
    """Keep verified source coordinates separate from cross-photo evidence."""
    pixels = np.asarray(image)
    preview = None
    if image.width * image.height > 1_000_000 and min(image.size) >= 48:
        preview = cv2.resize(pixels, (image.width // 4, image.height // 4), interpolation=cv2.INTER_AREA)
    matches = {}
    for ref in references:
        box = find_patch(pixels, ref.patch, preview)
        index = mask_for_patch(pixels, box, probabilities)
        if index is not None:
            matches.setdefault(index, box)
    return matches


def lower_fragment(probabilities, index):
    """Find a single continuation of a short torso across its bottom edge."""
    torso = probabilities[index] >= 0.50
    bounds = Image.fromarray(torso).getbbox()
    if not bounds:
        return None
    x, y, r, b = bounds
    width, height = r-x, b-y
    if height > 1.65 * width:
        return None
    contact = 0.02 * np.count_nonzero(torso)
    candidates = []
    for i, probability in enumerate(probabilities):
        if i == index:
            continue
        lower = probability >= 0.50
        if np.count_nonzero(lower & torso) < contact:
            continue
        left, top, right, bottom = Image.fromarray(lower).getbbox()
        overlap = min(right, r) - max(left, x)
        span = max(right, r) - min(left, x)
        if (overlap >= 0.70 * span and 0 < b-top <= 0.25 * height
                and bottom-b >= 0.75 * height and 2.25 * width <= bottom-y <= 5.5 * width):
            candidates.append(i)
    return candidates[0] if len(candidates) == 1 else None


def source_frame(image, probabilities, index, box, padding):
    """Recover a split body and respect the verified width of a torso crop."""
    lower = lower_fragment(probabilities, index)
    if lower is not None:
        # Other references in the same photo can reuse these predictions.
        probabilities = probabilities.copy()
        probabilities[index] = np.maximum(probabilities[index], probabilities[lower])
        probabilities[lower] = 0
    frame, alpha = group_matte(image, probabilities, index, [], padding)
    l, t, r, b = frame
    x, y, right, bottom = box
    # Only extend a top-aligned crop which agrees with the detected body.
    # The bystander mask still applies to all newly included pixels.
    overlap = min(right, r) - max(l, x)
    span = max(right, r) - min(l, x)
    if abs(y-t) < 0.15 * (b-t) and bottom-y < 0.65 * (b-t) and overlap > 0.55 * span:
        frame = min(l, x), t, max(r, right), b
    return frame, alpha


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


def foreground_probability(image, box, probability):
    left, top, right, bottom = box
    if probability.shape == (image.height, image.width):
        return probability[top:bottom, left:right]
    pixels = image.width * image.height
    if pixels < 1_000_000 or (right-left) * (bottom-top) > pixels / 8:
        return cv2.resize(probability, image.size, interpolation=cv2.INTER_LINEAR)[top:bottom, left:right]

    # A full 24 MP float mask costs 96 MB per person. Sample only the
    # candidate box, keeping the pixel centres of the full-frame resize.
    def samples(start, stop, original, scaled):
        pos = (np.arange(start, stop) + 0.5) * (original / scaled) - 0.5
        pos = np.clip(pos, 0, original - 1)
        lower = pos.astype(np.int32)
        return lower, np.minimum(lower + 1, original - 1), (pos - lower).astype(np.float32)

    x0, x1, dx = samples(left, right, probability.shape[1], image.width)
    y0, y1, dy = samples(top, bottom, probability.shape[0], image.height)
    rows = probability[y0[0]:y1[-1] + 1]
    across = rows[:, x0] * (1 - dx) + rows[:, x1] * dx
    return across[y0 - y0[0]] * (1 - dy[:, None]) + across[y1 - y0[0]] * dy[:, None]


def central_body(crop):
    """Remove the side strips most likely to contain another pedestrian."""
    dx = crop.width // 8
    return crop.crop((dx, 0, crop.width-dx, crop.height))


def soft_body(crop, probability):
    """Attenuate uncertain edges without imposing a hard silhouette."""
    alpha = cv2.GaussianBlur(probability, (5, 5), 1)[..., None]
    pixels = np.asarray(crop, dtype=np.float32) * alpha + 127 * (1-alpha)
    return Image.fromarray(pixels.astype(np.uint8))


def masked_appearance(image, box, probability):
    foreground = foreground_probability(image, box, probability) >= 0.50
    patch = np.asarray(image.crop(box))
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)
    # The global histogram handles pose changes. Three horizontal bands
    # distinguish e.g. a dark jacket and light trousers from the reverse.
    mask = foreground.astype(np.uint8)

    def histogram(region):
        bins = cv2.calcHist([lab[region]], [0, 1, 2], mask[region], [8, 8, 8], [0, 256] * 3)
        return np.sqrt(bins.ravel() / max(float(bins.sum()), 1))

    bands = [histogram(slice(i*len(lab)//3, (i+1)*len(lab)//3)) for i in range(3)]
    colors = np.stack([histogram(slice(None)), *bands])
    clean = Image.fromarray(np.where(foreground[..., None], patch, np.uint8(127)))
    return clean, colors


def texture_features(clean):
    """Extract scale and rotation invariant details from a masked body crop."""
    pixels = np.asarray(clean.convert("L"))
    scale = min(3.0, 640 / max(pixels.shape))
    size = tuple(max(1, round(n * scale)) for n in pixels.shape[::-1])
    gray = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC)
    sift = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.015)
    points, features = sift.detectAndCompute(gray, None)
    if len(points) < 8:
        return None
    # RootSIFT reduces the influence of a few high-contrast edges.
    features = np.sqrt(features / np.maximum(features.sum(axis=1, keepdims=True), 1))
    return np.float32([p.pt for p in points]), features


def texture_agrees(first, second):
    """Require distinctive features with a single coherent geometric transform."""
    if first is None or second is None:
        return False
    src, a = first
    dst, b = second
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {u.queryIdx: u.trainIdx for u, v in matcher.knnMatch(b, a, k=2)
               if u.distance < 0.90 * v.distance}
    matches = [(u.queryIdx, u.trainIdx) for u, v in matcher.knnMatch(a, b, k=2)
               if u.distance < 0.85 * v.distance and reverse.get(u.trainIdx) == u.queryIdx]
    if len(matches) < 8:
        return False
    i, j = np.array(matches).T
    transform, inliers = cv2.estimateAffinePartial2D(src[i], dst[j], ransacReprojThreshold=10)
    if transform is None or not 0.25 <= np.linalg.norm(transform[:, 0]) <= 4:
        return False
    common = src[i[inliers.ravel() > 0]]
    distinct = len(np.unique(common.round(), axis=0))
    return distinct >= max(8, 0.20 * len(matches)) and np.ptp(common, axis=0).max() >= 40


def select_body(plain, learned, colors, area):
    """Resolve a candidate using independent body views and foreground colour."""
    chromatic = colors[:, :, 0]
    layout = colors[:, :, 1:].mean(axis=2)
    combined = 0.55 * learned + 0.45 * chromatic
    eligible = (chromatic >= 0.80) & (learned >= 0.49)
    strongest = np.where(eligible, combined, 0).max(axis=1)
    selected = clear_match(strongest, 0.70, 0.035)
    if selected is None:
        # A similar global palette alone cannot resolve a close call.
        spatial = 0.55 * learned + 0.20 * chromatic + 0.25 * layout
        supported = (layout >= 0.85) & (learned >= 0.65)
        selected = clear_match(np.where(supported, spatial, 0).max(axis=1), 0.80, 0.035)
        if selected is not None and (not strongest[selected] or selected != np.argmax(strongest)):
            selected = None
    if selected is None and plain.shape[1] >= 2:
        # Uniforms and dark coats can give two candidates equally strong
        # global scores. Prefer consistent agreement across two portraits
        # on both the original OSNet view and the arrangement of colours.
        agreement = 0.55 * plain + 0.45 * layout
        ranked = np.partition(agreement, -2, axis=1)[:, -2:].mean(axis=1)
        selected = clear_match(ranked, 0.80, 0.04)
        if selected is not None and strongest[selected] < 0.78:
            selected = None
    if selected is None and plain.shape[1] >= 2:
        # Two different photos can agree strongly on the same unmodified
        # view even when another person wears very similar colours.
        consensus = np.partition(plain, -2, axis=1)[:, -2:].mean(axis=1)
        selected = clear_match(consensus, 0.68, 0.065)
        if selected is not None and strongest[selected] < 0.78:
            selected = None
    if selected is None:
        selected = clear_match(plain.max(axis=1), 0.83, 0.08)
    if selected is None:
        return None

    # Require more texture evidence on small background figures. Check the
    # winner after ranking, so a weak rival cannot make a close call clear.
    pixels = area[selected]
    minimum = 0.75 if pixels < 32**2 else 0.60 if pixels < 96**2 else 0.49
    # A weak descriptor and a matching palette can identify the wrong
    # person if the garments are in entirely different places.
    reliable = (learned[selected] >= 0.65) | (layout[selected] >= 0.60)
    return selected if np.any(reliable & (learned[selected] >= minimum)) else None


def needs_confirmation(plain, learned, pixels):
    """Require another view for a weak match to a small, distant figure."""
    if pixels >= 96**2 or np.any((learned >= 0.70) & (plain >= 0.60)):
        return False
    # Two good unmasked matches also corroborate a change in pose.
    return np.count_nonzero(plain >= 0.63) < 2


def lighting_candidate(plain, silhouette, colours, area):
    """Find an unambiguous body match with a weaker colour match under new lighting."""
    if len(plain) < 2:
        return None
    winner = clear_match(plain.max(axis=1), 0.70, 0.10)
    if winner is None or area[winner] < 32**2:
        return None
    # Check all three views against the same photograph. High scores on
    # unrelated reference photos do not constitute a single strong match.
    ref = np.argmax(plain[winner])
    if silhouette[winner, ref] >= 0.60 and 0.55 <= colours[winner, ref, 0] < 0.80:
        return winner, ref
    return None


def close_contenders(plain, learned, colours, area):
    """Choose a close race between well-supported foreground people for a second look."""
    if plain.shape[1] < 2:
        return None
    scores = (0.55 * learned + 0.45 * colours[:, :, 0]).max(axis=1)
    tied = np.flatnonzero(scores >= scores.max() - 0.04)
    leader = np.argmax(scores)
    if (2 <= len(tied) <= 3 and scores[leader] >= 0.77 and all(area[i] >= 96**2 for i in tied)
            and np.count_nonzero(plain[leader] >= 0.60) >= 2 and leader == np.argmax(plain.max(axis=1))):
        return leader, tied
    return None


def appearance_matte(image, probabilities, index, padding, *, subject=None):
    """Keep pixels owned by the matched person after checking competing masks."""
    original = subject is None
    subject = probabilities[index] if original else subject
    competitor = np.zeros_like(subject)
    core = probabilities[index] >= 0.50
    area = np.count_nonzero(core)
    for i, candidate in enumerate(probabilities):
        if i != index:
            # A small torso fragment entirely inside a verified full-body
            # proposal should not punch a hole in the refined result.
            if not original:
                other = candidate >= 0.50
                size = np.count_nonzero(other)
                if size < area / 3 and np.count_nonzero(core & other) >= 0.90 * size:
                    continue
            np.maximum(competitor, candidate, out=competitor)
    owned = refine_mask(probabilities, index) if original else subject >= 0.35
    pressure = np.count_nonzero(core & (competitor >= 0.55)) / max(1, area)
    if original and 0.15 <= pressure <= 0.50:
        # In partial overlaps, keep only confident subject pixels.
        # Low-confidence parts of the same proposal can trail onto clothing.
        owned &= subject >= 0.45
    # A small contested border on a confident mask is safe to trim.
    # For large overlaps that rule can delete a whole shoulder or torso.
    sharp_edge = (pressure < 0.15 and (not original or pressure >= 0.05)
                  and area and probabilities[index][core].mean() >= 0.88)
    margin = 0.20 if sharp_edge else -0.12
    owned &= (competitor < 0.35) | (subject >= competitor + margin)
    matte = Image.fromarray(owned.astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
    return padded_bounds(matte.getbbox(), image.size, padding), matte


class AppearanceMatcher:
    def __init__(self, model_dir):
        # Some runtimes initialise telemetry during import.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise RuntimeError(
                "-b needs the cutout extra / -b 需要安裝 cutout 選用套件。\n"
                "Setup / 安裝指南 https://github.com/NathanVong/SoloCrop#quick-start"
            ) from err

        self.model_dir = model_dir
        self.aligned_faces = None
        weights = ensure_model(model_dir, WEIGHTS_BASE, WEIGHTS_NAME, WEIGHTS_SHA256)
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, max(1, cv2.getNumThreads()))
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.network = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        self.input_name = self.network.get_inputs()[0].name

    def embed(self, images):
        patches = [cv2.resize(np.asarray(image), (128, 256), interpolation=cv2.INTER_LINEAR) for image in images]
        normalized = [(rgb.astype(np.float32) / 255 - MEAN) / STD for rgb in patches]
        batches = []
        for start in range(0, len(normalized), 12):
            batch = normalized[start:start+12]
            output = self.network.run(None, {self.input_name: cv2.dnn.blobFromImages(batch)})[0]
            batches.append(output.reshape(len(batch), -1))
        features = np.concatenate(batches)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)

    def reference(self, image, detector, segmenter):
        pixels = np.asarray(image)
        patch = pixels.copy() if usable_patch(pixels) else None
        if min(image.size) < 24 and patch is not None:
            return AppearanceReference((), None, patch, False, None)
        faces, features = detector.reference_embeddings(image)
        face = detector.reference(image, vectors=features) if len(faces) == 1 else ()
        close_face = bool(face and faces[0][3] - faces[0][1] >= 0.35 * image.height)
        body = colors = texture = None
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
                        crop = image.crop(box)
                        soft = soft_body(crop, foreground_probability(image, box, probabilities[index]))
                        body = self.embed([crop, clean, central_body(crop), soft])
                        texture = texture_features(clean)
                        if face and face_mask_match(probabilities, faces[0], image.size) != index:
                            face = ()
        if not face and body is None and patch is None:
            raise UnusableReference("No usable reference person / 找不到可用的參考人物")
        face_size = min(faces[0][2] - faces[0][0], faces[0][3] - faces[0][1]) if face else 0
        return AppearanceReference(face, body, patch, close_face, colors, face_size, texture)

    def locate(self, image, detector, references, threshold, predictions, *, matches=None):
        boxes, probabilities = predictions
        if not len(boxes):
            raise Skip("No person mask detected / 未偵測到人物遮罩")

        if matches is None:
            matches = source_matches(image, references, probabilities)
        if len(matches) == 1:
            return next(iter(matches)), None, []

        # Close-ups carry stronger face evidence than faces in a body photo.
        face_references = tuple(ref.face for ref in references if ref.close_face)
        faces = []
        reliable_face = bool(face_references)
        if not face_references:
            # A distant face in a full-body photograph can match a bystander.
            # Prefer its appearance descriptor when facial detail is scarce.
            face_references = tuple(
                ref.face for ref in references if ref.face and (ref.body is None or ref.face_size >= 40)
            )
        if face_references:
            profile = face_references[0] if len(face_references) == 1 else ReferenceSet(face_references)
            try:
                # A high-resolution portrait can occupy less than a third
                # of a full-body photo. Keep the stricter distance limit
                # for small faces without another usable view.
                detailed = sum(ref.face_size >= 48 for ref in references)
                large = any(ref.face_size >= 128 for ref in references)
                face_limit = 0.48 if detailed >= 2 or large else 0.43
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

        # A second portrait can have a prominent central face and several
        # background faces. Only admit it if alignment finds a unique subject
        # and two reference descriptors corroborate the match.
        portraits = [ref.patch for ref in references if ref.patch is not None and (ref.close_face or not ref.face)]
        if reliable_face and len(portraits) >= 2:
            from .sface import AlignedFaces

            if self.aligned_faces is None:
                self.aligned_faces = AlignedFaces(self.model_dir)
            recovery = self.aligned_faces.locate(image, portraits, probabilities, face_mask_match,
                                                 threshold=threshold, require_pair=len(face_references) < 2)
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
        reference_colors = np.stack([ref.colors for ref in references])
        similarities = np.einsum("ijk,ljk->ilj", np.stack(colors), reference_colors)
        area = np.count_nonzero(probabilities >= 0.50, axis=(1, 2))[valid]
        selected = select_body(plain, learned, similarities, area)
        if selected is not None:
            if needs_confirmation(plain[selected], learned[selected], area[selected]):
                middle = self.embed([central_body(crops[3*selected])])[0]
                detail = profiles[:, 2] @ middle
                if not np.any((detail >= 0.70) & (plain[selected] >= 0.60)):
                    return None
            return valid[selected]

        shifted = lighting_candidate(plain, silhouette, similarities, area)
        if shifted is not None:
            winner, ref = shifted
            middle = self.embed([central_body(crops[3*winner])])[0]
            if profiles[ref, 2] @ middle >= 0.65:
                return valid[winner]

        # A hard mask can remove clothing detail on an uncertain boundary.
        contenders = close_contenders(plain, learned, similarities, area)
        if contenders is not None:
            leader, tied = contenders
            soft = [soft_body(crops[3*i], foreground_probability(image, boxes[valid[i]], probabilities[valid[i]]))
                    for i in tied]
            confirmation = self.embed(soft) @ profiles[:, 3].T
            best = clear_match(confirmation.max(axis=1), 0.60, 0.08)
            if best is not None and tied[best] == leader:
                return valid[leader]

        # When a pose makes the body embedding inconclusive, matching
        # clothing colours alone cannot prove identity. Check printed
        # patterns and other local details on the foreground instead.
        plausible = ((learned >= 0.49) & (similarities[:, :, 0] >= 0.80)
                     & (similarities[:, :, 1:].mean(axis=2) >= 0.70))
        candidates = np.flatnonzero((area >= 64**2) & (plausible.sum(axis=1) >= 2))
        if not 1 <= len(candidates) <= 3:
            return None
        confirmed = []
        for i in candidates:
            texture = texture_features(crops[3*i+1])
            if any(texture_agrees(texture, references[j].texture) for j in np.flatnonzero(plausible[i])):
                confirmed.append(valid[i])
        return confirmed[0] if len(confirmed) == 1 else None

    def frame(self, image, detector, references, threshold, padding, predictions, *, segmenter=None):
        if segmenter is not None:
            predictions = segmenter.resolve_overlaps(image, predictions)
        probabilities = predictions[1]
        matches = source_matches(image, references, probabilities)
        selected, face, neighbours = self.locate(image, detector, references, threshold, predictions, matches=matches)
        if segmenter is not None:
            probabilities = segmenter.refine_boundary(image, probabilities, selected)
        if len(matches) == 1:
            return source_frame(image, probabilities, selected, matches[selected], padding)
        fragmented = False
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
                probabilities = np.concatenate((subject[None], others))
                selected = 0
                if face is not None:
                    return group_matte(image, probabilities, selected, neighbours, padding,
                                       detector=detector, face=face)
                fragmented = True
        if segmenter is not None and face is not None:
            extended = segmenter.extend_occluded(image, probabilities, selected, face)
            if extended is not None:
                return group_matte(image, extended, selected, neighbours, padding, detector=detector, face=face)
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
            refined = segmenter.refine_pose(image, probabilities[selected], fragmented=fragmented) if segmenter else None
            return appearance_matte(image, probabilities, selected, padding, subject=refined)
        return group_matte(
            image, probabilities, selected, neighbours, padding, detector=detector, face=face
        )
