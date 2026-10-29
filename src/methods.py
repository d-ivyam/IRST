"""Candidate-stage methods: score maps and their default threshold grids."""

import numpy as np

from src.detector import (
    calculate_local_contrast,
    calculate_multiscale_ring_contrast,
    calculate_normalized_contrast,
    calculate_ring_contrast,
    calculate_ring_difference,
    calculate_tophat,
)


GRAY_GRID = [8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 31, 35, 40, 45, 50]
SIGMA_GRID = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0,
              3.5, 4.0, 4.5, 5.0, 6.0]
TOPHAT_GRID = [4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60]

# name -> (score function, default thresholds, units)
METHODS = {
    "baseline": (lambda im: calculate_local_contrast(im, 15), GRAY_GRID, "gray"),
    "norm_contrast": (
        lambda im: calculate_normalized_contrast(im, 15, 2.0), SIGMA_GRID, "sigma"
    ),
    "ring_contrast": (
        lambda im: calculate_ring_contrast(im, 15, 5, 2.0), SIGMA_GRID, "sigma"
    ),
    "ring_difference": (
        lambda im: calculate_ring_difference(im, 15, 5), GRAY_GRID, "gray"
    ),
    "multiscale_ring": (
        lambda im: calculate_multiscale_ring_contrast(im, min_std=2.0),
        SIGMA_GRID, "sigma",
    ),
    "tophat_5": (lambda im: calculate_tophat(im, 5), TOPHAT_GRID, "gray"),
    "tophat_9": (lambda im: calculate_tophat(im, 9), TOPHAT_GRID, "gray"),
    "tophat_15": (lambda im: calculate_tophat(im, 15), TOPHAT_GRID, "gray"),
}


def score_map(method: str, image: np.ndarray) -> np.ndarray:
    return METHODS[method][0](image)
