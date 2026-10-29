
import cv2
import numpy as np


def calculate_local_contrast(
    image: np.ndarray,
    window_size: int = 15,
) -> np.ndarray:
    """Return positive local contrast as a float32 array."""
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")

    local_mean = cv2.blur(image, (window_size, window_size))

    difference = (
        image.astype(np.float32)
        - local_mean.astype(np.float32)
    )

    return np.maximum(difference, 0)


def calculate_normalized_contrast(
    image: np.ndarray,
    window_size: int = 15,
    min_std: float = 2.0,
) -> np.ndarray:
    """Return positive local contrast in units of local standard deviation.

    (image - local mean) / max(local std, min_std), clipped at 0.
    min_std keeps flat regions from blowing up tiny differences.
    """
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")

    if min_std <= 0:
        raise ValueError("min_std must be positive.")

    pixels = image.astype(np.float64)
    kernel = (window_size, window_size)

    local_mean = cv2.blur(pixels, kernel)
    local_sq_mean = cv2.blur(pixels * pixels, kernel)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0))

    difference = pixels - local_mean
    normalized = difference / np.maximum(local_std, min_std)

    return np.maximum(normalized, 0).astype(np.float32)


def _ring_statistics(
    image: np.ndarray,
    outer: int,
    inner: int,
) -> tuple:
    """Return (pixels, ring mean, ring std) as float32 arrays.

    The ring is the outer x outer window minus the central inner x inner
    block, computed with unnormalized box-filter sums.
    """
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    for size in (outer, inner):
        if size < 1 or size % 2 == 0:
            raise ValueError("outer and inner must be positive odd integers.")

    if inner >= outer:
        raise ValueError("inner must be smaller than outer.")

    pixels = image.astype(np.float32)
    squares = pixels * pixels

    def box_sum(values, size):
        return cv2.boxFilter(
            values, cv2.CV_32F, (size, size), normalize=False
        )

    count = np.float32(outer * outer - inner * inner)
    ring_sum = box_sum(pixels, outer) - box_sum(pixels, inner)
    ring_sq_sum = box_sum(squares, outer) - box_sum(squares, inner)

    ring_mean = ring_sum / count
    ring_var = np.maximum(ring_sq_sum / count - ring_mean * ring_mean, 0)

    return pixels, ring_mean, np.sqrt(ring_var)


def calculate_ring_contrast(
    image: np.ndarray,
    outer: int = 15,
    inner: int = 5,
    min_std: float = 2.0,
) -> np.ndarray:
    """Return (pixel - ring mean) / max(ring std, min_std), clipped at 0.

    The central inner block is excluded from the background statistics,
    so a small target cannot inflate its own mean or std.
    """
    if min_std <= 0:
        raise ValueError("min_std must be positive.")

    pixels, ring_mean, ring_std = _ring_statistics(image, outer, inner)
    normalized = (pixels - ring_mean) / np.maximum(ring_std, min_std)

    return np.maximum(normalized, 0).astype(np.float32)


def calculate_ring_difference(
    image: np.ndarray,
    outer: int = 15,
    inner: int = 5,
) -> np.ndarray:
    """Return pixel - ring mean on the gray-level scale, clipped at 0."""
    pixels, ring_mean, _ = _ring_statistics(image, outer, inner)
    return np.maximum(pixels - ring_mean, 0).astype(np.float32)


MULTISCALE_RINGS = ((9, 3), (15, 5), (21, 7))


def calculate_multiscale_ring_contrast(
    image: np.ndarray,
    scales: tuple = MULTISCALE_RINGS,
    min_std: float = 2.0,
) -> np.ndarray:
    """Return the pixelwise max of ring contrasts over (outer, inner) scales."""
    maps = [
        calculate_ring_contrast(image, outer, inner, min_std)
        for outer, inner in scales
    ]
    return np.maximum.reduce(maps)


def calculate_tophat(
    image: np.ndarray,
    size: int = 9,
) -> np.ndarray:
    """Return the white top-hat (image - opening) with an elliptical element."""
    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if size < 1:
        raise ValueError("size must be positive.")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    return tophat.astype(np.float32)


def suppress_border(
    prediction: np.ndarray,
    margin: int = 0,
) -> np.ndarray:
    """Remove predicted pixels within margin pixels of the borders."""
    if margin < 0:
        raise ValueError("margin cannot be negative.")

    if margin == 0:
        return prediction.copy()

    height, width = prediction.shape

    if 2 * margin >= min(height, width):
        raise ValueError("Margin is too large for this image.")

    filtered = prediction.copy()
    filtered[:margin, :] = False
    filtered[-margin:, :] = False
    filtered[:, :margin] = False
    filtered[:, -margin:] = False

    return filtered


def detect_targets(
    image: np.ndarray,
    threshold: float = 40,
    window_size: int = 15,
    border_margin: int = 8,
) -> dict:
    """Run detection and return intermediate arrays and prediction."""
    contrast = calculate_local_contrast(image, window_size)

    raw_prediction = contrast > threshold
    prediction = suppress_border(raw_prediction, border_margin)

    return {
        "contrast": contrast,
        "raw_prediction": raw_prediction,
        "prediction": prediction,
    }
