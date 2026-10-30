"""Pd-vs-Fa curve summaries used for the headline comparison."""

import math

import numpy as np


PD_TARGETS = (0.95, 0.90, 0.85)


def fa_at_pd(pd_values, fa_values, target: float) -> float:
    """Fa linearly interpolated at a target centroid Pd.

    Operating points are ordered by increasing Fa (for a threshold sweep,
    decreasing threshold). Walking along that order, the first point with
    Pd >= target and its predecessor are interpolated linearly in Fa, which
    gives the lowest-Fa crossing even when Pd is not monotonic.

    If the sparsest point already reaches the target, its Fa is returned
    (an upper bound). If the target is never reached, NaN is returned.
    """
    pd_values = np.asarray(pd_values, dtype=float)
    fa_values = np.asarray(fa_values, dtype=float)
    if pd_values.shape != fa_values.shape or pd_values.size == 0:
        raise ValueError("pd_values and fa_values must be non-empty and equal length.")

    order = np.lexsort((-pd_values, fa_values))
    pd_sorted = pd_values[order]
    fa_sorted = fa_values[order]

    reached = np.flatnonzero(pd_sorted >= target)
    if reached.size == 0:
        return math.nan

    i = int(reached[0])
    if i == 0:
        return float(fa_sorted[0])

    pd_low, pd_high = pd_sorted[i - 1], pd_sorted[i]
    fa_low, fa_high = fa_sorted[i - 1], fa_sorted[i]
    if pd_high == pd_low:
        return float(fa_high)

    weight = (target - pd_low) / (pd_high - pd_low)
    return float(fa_low + weight * (fa_high - fa_low))


def curve_summary(rows: list) -> dict:
    """Headline numbers for one sweep (list of metric dicts)."""
    pd_values = [r["Pd"] for r in rows]
    fa_values = [r["Fa_x1e6"] for r in rows]

    summary = {
        f"Fa@{target:.2f}": fa_at_pd(pd_values, fa_values, target)
        for target in PD_TARGETS
    }
    summary["best_nIoU"] = max(r["nIoU"] for r in rows)
    summary["max_Pd"] = max(pd_values)
    return summary


def format_fa(value: float) -> str:
    return "not reached" if math.isnan(value) else f"{value:.1f}"


def contiguous_ranges(x, mask) -> list:
    """[(start, end), ...] of the runs of consecutive x values where mask is True."""
    x, mask = np.asarray(x), np.asarray(mask, dtype=bool)
    ranges, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(mask) - 1):
            end = i if flag else i - 1
            ranges.append((float(x[start]), float(x[end])))
            start = None
    return ranges
