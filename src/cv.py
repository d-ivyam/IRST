"""Image-level fold assignment for the stability study (train+val only)."""

import numpy as np


def make_folds(n_items: int, k: int, seed: int) -> np.ndarray:
    """Fold id (0..k-1) per item, shuffled with a fixed seed, sizes differing by <= 1."""
    if not 2 <= k <= n_items:
        raise ValueError("Need 2 <= k <= n_items.")
    order = np.random.default_rng(seed).permutation(n_items)
    folds = np.empty(n_items, dtype=np.int64)
    folds[order] = np.arange(n_items) % k
    return folds


def inner_split(indices: np.ndarray, val_fraction: float, seed: int) -> tuple:
    """Split item indices into (inner_train, inner_val) with a fixed seed."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1).")
    shuffled = np.random.default_rng(seed).permutation(np.asarray(indices))
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])
