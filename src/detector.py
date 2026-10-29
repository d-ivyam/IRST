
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
