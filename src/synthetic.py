"""Synthetic data from val images: clean backgrounds, extracted targets, insertion
and degradations. Everything built with this module is SIMULATED.
"""

import cv2
import numpy as np


INPAINT_DILATE = 3
MAX_TARGET_AREA = 150
MARGIN = 2


def inpaint_background(image, mask, dilate=INPAINT_DILATE, radius=3):
    """Remove the real targets: inpaint the GT mask dilated by `dilate` px."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
    region = cv2.dilate(mask.astype(np.uint8), kernel)
    return cv2.inpaint(image, region, radius, cv2.INPAINT_TELEA)


def extract_targets(image, mask, background, source="", max_area=MAX_TARGET_AREA,
                    margin=MARGIN):
    """Targets with area <= max_area as deviation patches from the background.

    Each target: deviation (image - background, float32) and soft mask over the
    GT crop plus margin, the hard GT mask, its centroid in patch coordinates,
    area, the source image name and the position in the source image.
    """
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    h, w = image.shape
    out = []
    for t in range(1, count):
        x, y, bw, bh, area = stats[t]
        if area > max_area:
            continue
        x0, y0 = max(x - margin, 0), max(y - margin, 0)
        x1, y1 = min(x + bw + margin, w), min(y + bh + margin, h)
        hard = labels[y0:y1, x0:x1] == t
        grown = cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        soft = np.maximum(cv2.GaussianBlur(grown, (0, 0), 0.7), hard.astype(np.float32))
        deviation = (image[y0:y1, x0:x1].astype(np.float32)
                     - background[y0:y1, x0:x1].astype(np.float32))
        ys, xs = np.nonzero(hard)
        out.append({
            "deviation": deviation, "soft": np.clip(soft, 0, 1), "mask": hard,
            "centre": (float(xs.mean()), float(ys.mean())), "area": int(area),
            "source": source, "origin": (float(centroids[t][0]), float(centroids[t][1])),
        })
    return out


def _translation(target, centre):
    cx, cy = target["centre"]
    return np.float32([[1, 0, centre[0] - cx], [0, 1, centre[1] - cy]])


def render_deviation(shape, target, centre):
    """Float deviation field of the target placed with its centroid at centre (x, y)."""
    field = (target["deviation"] * target["soft"]).astype(np.float32)
    return cv2.warpAffine(field, _translation(target, centre), (shape[1], shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def render_mask(shape, target, centre):
    """Hard GT mask of the placed target (bilinear coverage > 0.5, at least one pixel)."""
    coverage = cv2.warpAffine(target["mask"].astype(np.float32), _translation(target, centre),
                              (shape[1], shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = coverage > 0.5
    if not mask.any() and coverage.max() > 0:
        mask[np.unravel_index(np.argmax(coverage), coverage.shape)] = True
    return mask


def insert(background, target, centre, alpha=1.0):
    """Add alpha * deviation at a sub-pixel centre. Returns (uint8 image, GT mask)."""
    image = background.astype(np.float32)
    if alpha != 0:
        image = image + alpha * render_deviation(background.shape, target, centre)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), render_mask(
        background.shape, target, centre)


def fits(shape, target, centre, border=0):
    """True if the target patch at centre lies inside the frame with `border` px to spare."""
    ph, pw = target["deviation"].shape
    cx, cy = target["centre"]
    x0, y0 = centre[0] - cx, centre[1] - cy
    return (x0 >= border and y0 >= border and x0 + pw <= shape[1] - border
            and y0 + ph <= shape[0] - border)


def add_noise(image, sigma, rng):
    """Additive Gaussian noise of `sigma` gray levels."""
    if sigma == 0:
        return image.copy()
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def blur_target(target, sigma):
    """Target after a Gaussian PSF of `sigma` px (total deviation kept); GT mask unchanged."""
    if sigma == 0:
        return target
    pad = int(np.ceil(3 * sigma))
    field = np.pad(target["deviation"] * target["soft"], pad)
    blurred = cv2.GaussianBlur(field.astype(np.float32), (0, 0), sigma)
    cx, cy = target["centre"]
    return dict(target, deviation=blurred, soft=np.ones_like(blurred),
                mask=np.pad(target["mask"], pad), centre=(cx + pad, cy + pad))


def downscale(image, mask, factor):
    """Range simulation: area-downscale the image; the mask by max-pooling."""
    if factor == 1:
        return image.copy(), mask.copy()
    size = (max(1, int(round(image.shape[1] * factor))), max(1, int(round(image.shape[0] * factor))))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    return small, small_mask


def shift_image(image, dx, dy):
    """Sub-pixel global shift (platform jitter) with reflected borders."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, m, (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def val_library(samples):
    """Inpainted backgrounds and extracted targets for a list of (name, image, mask)."""
    backgrounds, targets = {}, []
    for name, image, mask in samples:
        background = inpaint_background(image, mask)
        backgrounds[name] = background
        targets += extract_targets(image, mask, background, source=name)
    return backgrounds, targets
