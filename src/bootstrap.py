"""Bootstrap over images for pooled ratio metrics (Pd, Fa) and Fa-at-Pd ratios.

A resample is a vector of multinomial counts: how many times each image is
drawn. Pooled metrics are then weighted sums of per-image counts, so every
resample keeps the dataset's pooling rule (sum of detections / sum of targets,
sum of false-alarm pixels / sum of pixels).
"""

import numpy as np

from src.curves import fa_at_pd


def bootstrap_weights(n_images: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, n_images) draw counts; each row sums to n_images."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_images, np.full(n_images, 1.0 / n_images), size=resamples)


def pooled_rate(weights: np.ndarray, numerator, denominator, scale: float = 1.0) -> np.ndarray:
    """Pooled ratio per resample. numerator/denominator: (n_images,) or
    (n_images, n_points) per-image counts; returns (resamples[, n_points])."""
    num = weights @ np.asarray(numerator, dtype=float)
    den = weights @ np.asarray(denominator, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den * scale, np.nan)


def fa_at_pd_per_resample(pd: np.ndarray, fa: np.ndarray, target: float) -> np.ndarray:
    """fa_at_pd for every resample row of (resamples, n_points) Pd/Fa sweeps."""
    return np.array([fa_at_pd(p, f, target) for p, f in zip(pd, fa)])


def percentile_interval(values, level: float = 0.95) -> tuple:
    """Percentile interval of the finite values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(v, tail)), float(np.percentile(v, 100 - tail))
