"""Candidate components and their handcrafted features for false-alarm rejection."""

import cv2
import numpy as np

from src.components import extract_components
from src.methods import score_map


FEATURE_NAMES = [
    "area", "bbox_w", "bbox_h", "aspect", "fill",
    "peak_score", "mean_score",
    "peak_intensity", "mean_intensity",
    "ring_mean", "ring_std", "mean_minus_ring", "peak_minus_ring",
    "local_std", "contrast_to_local_std",
    "hu1", "hu2", "eccentricity",
    "border_distance",
    "image_mean", "image_std", "candidates_in_image", "score_rank_in_image",
]

RING_WIDTH = 3      # pixels of the ring around the blob
LOCAL_PAD = 10      # pixels around the bbox for the local std


def candidates(image, mask, method, threshold):
    """Score map and components of method > threshold (mask may be all False)."""
    scores = score_map(method, image)
    if mask is None:
        mask = np.zeros(image.shape, dtype=bool)
    components = extract_components(scores > threshold, mask)
    return scores, components


def labels_for(components):
    """1 if the component overlaps any GT target, else 0."""
    return np.array([len(o) > 0 for o in components["overlaps"]], dtype=np.int8)


def component_features(image, scores, components):
    """Return an (n, len(FEATURE_NAMES)) float32 feature matrix."""
    labels = components["labels"]
    stats = components["stats"]
    centroids = components["centroids"]
    height, width = image.shape
    n = len(stats)

    pixels = image.astype(np.float32)
    image_mean = float(pixels.mean())
    image_std = float(pixels.std())
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * RING_WIDTH + 1, 2 * RING_WIDTH + 1)
    )

    features = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    peaks = np.zeros(n, dtype=np.float32)

    for i in range(n):
        x, y, w, h, area = stats[i]
        pad = LOCAL_PAD
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, width), min(y + h + pad, height)

        crop_labels = labels[y0:y1, x0:x1]
        crop_pixels = pixels[y0:y1, x0:x1]
        crop_scores = scores[y0:y1, x0:x1]
        blob = crop_labels == i + 1

        ring = cv2.dilate(blob.astype(np.uint8), kernel).astype(bool) & ~blob
        surround = ~blob

        blob_pixels = crop_pixels[blob]
        blob_scores = crop_scores[blob]
        ring_pixels = crop_pixels[ring] if ring.any() else crop_pixels[surround]

        peak_score = float(blob_scores.max())
        peaks[i] = peak_score
        mean_intensity = float(blob_pixels.mean())
        ring_mean = float(ring_pixels.mean()) if ring_pixels.size else mean_intensity
        ring_std = float(ring_pixels.std()) if ring_pixels.size else 0.0
        local_std = float(crop_pixels[surround].std()) if surround.any() else 0.0

        moments = cv2.moments(blob.astype(np.uint8), binaryImage=True)
        hu = cv2.HuMoments(moments).ravel()
        mu20, mu02, mu11 = moments["mu20"], moments["mu02"], moments["mu11"]
        root = np.sqrt(max((mu20 - mu02) ** 2 + 4 * mu11 ** 2, 0.0))
        major, minor = mu20 + mu02 + root, mu20 + mu02 - root
        eccentricity = np.sqrt(1 - minor / major) if major > 0 else 0.0

        cx, cy = centroids[i]
        border = min(cx, cy, width - 1 - cx, height - 1 - cy)

        features[i] = [
            area, w, h, max(w, h) / max(min(w, h), 1), area / (w * h),
            peak_score, float(blob_scores.mean()),
            float(blob_pixels.max()), mean_intensity,
            ring_mean, ring_std, mean_intensity - ring_mean,
            float(blob_pixels.max()) - ring_mean,
            local_std, (mean_intensity - ring_mean) / max(local_std, 1.0),
            -np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12),
            -np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12),
            eccentricity,
            border,
            image_mean, image_std, n, 0,
        ]

    if n:
        # 0 = highest peak score in the image
        rank = np.empty(n, dtype=np.float32)
        rank[np.argsort(-peaks, kind="stable")] = np.arange(n)
        features[:, FEATURE_NAMES.index("score_rank_in_image")] = rank

    return features


def strip_labels(components):
    """Drop the label image so components can be cached cheaply."""
    return {k: v for k, v in components.items() if k != "labels"}
