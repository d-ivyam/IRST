import numpy as np

from src.detector import calculate_normalized_contrast


def test_normalized_contrast_flat_image_is_zero():
    image = np.full((50, 50), 100, dtype=np.uint8)
    contrast = calculate_normalized_contrast(image, window_size=15, min_std=2.0)
    assert np.all(contrast == 0)


def test_normalized_contrast_bright_pixel_only_positive_at_pixel():
    image = np.full((50, 50), 100, dtype=np.uint8)
    image[25, 25] = 200
    contrast = calculate_normalized_contrast(image, window_size=15, min_std=2.0)

    assert contrast[25, 25] > 0
    contrast[25, 25] = 0
    assert np.all(contrast == 0)
