"""Candidate sets and probability-cutoff sweeps for learned false-alarm rejection."""

from multiprocessing import Pool

import numpy as np

from src.components import image_counts, summarize_counts
from src.features import candidates, component_features, labels_for, strip_labels


CANDIDATE_METHOD = "multiscale_ring"
CANDIDATE_THRESHOLD = 2.0
MATCH_DISTANCE = 3.0


def _candidate_job(job):
    name, image, mask, method, threshold = job
    scores, components = candidates(image, mask, method, threshold)
    return {
        "name": name,
        "components": strip_labels(components),
        "features": component_features(image, scores, components),
        "labels": labels_for(components),
    }


def build_candidates(samples, method=CANDIDATE_METHOD,
                     threshold=CANDIDATE_THRESHOLD, workers=None):
    """Per-image candidate components, features and overlap labels.

    workers=0 runs the same per-image job sequentially in this process.
    """
    jobs = [(name, image, mask, method, threshold) for name, image, mask in samples]
    if workers == 0:
        return [_candidate_job(job) for job in jobs]
    with Pool(workers) as pool:
        return pool.map(_candidate_job, jobs, chunksize=2)


def stack(candidate_sets):
    X = np.concatenate([c["features"] for c in candidate_sets])
    y = np.concatenate([c["labels"] for c in candidate_sets]).astype(np.float64)
    return X, y


def split_scores(candidate_sets, scores):
    """Split a flat score array back into per-image arrays."""
    sizes = [len(c["labels"]) for c in candidate_sets]
    return np.split(np.asarray(scores), np.cumsum(sizes)[:-1])


def balanced_weights(y):
    positives = max(y.sum(), 1)
    negatives = max(len(y) - y.sum(), 1)
    return np.where(y > 0, len(y) / (2 * positives), len(y) / (2 * negatives))


def cutoff_grid(scores, points=200):
    """Score quantiles (dense where most candidates are) plus a uniform grid
    (dense where the few high-probability candidates are)."""
    quantiles = np.quantile(np.asarray(scores), np.linspace(0, 1, points))
    uniform = np.linspace(0, 1, points + 1)
    return np.unique(np.concatenate([quantiles, uniform]))


def cutoff_sweep(candidate_sets, per_image_scores, cutoffs, method_name):
    """Metrics rows (one per cutoff) keeping components with score >= cutoff."""
    rows = []
    for cutoff in cutoffs:
        counts = [
            image_counts(c["components"], s >= cutoff, MATCH_DISTANCE)
            for c, s in zip(candidate_sets, per_image_scores)
        ]
        rows.append({"method": method_name, "threshold": float(cutoff),
                     **summarize_counts(counts)})
    return rows


def operating_point(rows, pd_target=0.95):
    """Lowest-Fa row with Pd >= pd_target (highest cutoff on ties)."""
    eligible = [r for r in rows if r["Pd"] >= pd_target]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (r["Fa_x1e6"], -r["threshold"]))
