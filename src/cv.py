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


def group_kfold(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold id per item such that no group is split across folds.

    Groups are shuffled with a fixed seed, then assigned largest-first to the
    fold with the fewest items (GroupKFold-style balancing).
    """
    groups = np.asarray(groups)
    unique, sizes = np.unique(groups, return_counts=True)
    if not 2 <= k <= len(unique):
        raise ValueError("Need 2 <= k <= number of groups.")
    order = np.random.default_rng(seed).permutation(len(unique))
    order = order[np.argsort(-sizes[order], kind="stable")]
    fold_of_group = {}
    load = np.zeros(k, dtype=np.int64)
    for g in order:
        fold = int(np.argmin(load))
        fold_of_group[unique[g]] = fold
        load[fold] += sizes[g]
    return np.array([fold_of_group[g] for g in groups], dtype=np.int64)


def inner_group_split(indices: np.ndarray, groups: np.ndarray, val_fraction: float,
                      seed: int) -> tuple:
    """Split item indices into (inner_train, inner_val) without splitting groups.

    groups[i] is the group of indices[i]. Shuffled groups are added to the
    inner-val side until it holds at least val_fraction of the items.
    """
    indices, groups = np.asarray(indices), np.asarray(groups)
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1).")
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("Need at least two groups.")
    target = val_fraction * len(indices)
    val_groups, count = [], 0
    for g in np.random.default_rng(seed).permutation(unique):
        if count >= target or len(val_groups) == len(unique) - 1:
            break
        val_groups.append(g)
        count += int(np.sum(groups == g))
    is_val = np.isin(groups, val_groups)
    return np.sort(indices[~is_val]), np.sort(indices[is_val])
