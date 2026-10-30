"""Run a saved configuration: candidates -> learned rejector -> cutoff.

The configuration is the JSON written to outputs/final_config.json.
"""

import json
from pathlib import Path

import numpy as np

from src.components import image_counts, summarize_counts
from src.gbm import HistGBM
from src.rejector import build_candidates
from src.tiny_cnn import TinyCNN, extract_patches


REJECTORS = ("gbm", "cnn", "gbm_cnn_mean")


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        config = json.load(f)
    if config["rejector"] not in REJECTORS:
        raise ValueError(f"Unknown rejector: {config['rejector']}")
    return config


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def score_candidates(samples, config, workers=None):
    """Return (candidate_sets, per-image probability arrays) for samples.

    workers=0 computes candidates sequentially (no multiprocessing); the
    results are identical.
    """
    candidate_sets = build_candidates(
        samples, config["candidate_method"], config["candidate_threshold"], workers)
    rejector = config["rejector"]

    gbm = HistGBM.load(config["gbm_model"]) if "gbm" in rejector else None
    cnn = TinyCNN.load(config["cnn_model"]) if "cnn" in rejector else None
    images = {name: image for name, image, _ in samples}

    scores = []
    for c in candidate_sets:
        X = c["features"]
        if len(X) == 0:
            scores.append(np.empty(0))
            continue
        parts = []
        if gbm is not None:
            parts.append(gbm.predict_proba(X))
        if cnn is not None:
            patches = extract_patches(images[c["name"]], c["components"]["centroids"])
            parts.append(cnn.predict_proba(patches, signed_log(X) if cnn.n_features else None))
        scores.append(np.mean(parts, axis=0))
    return candidate_sets, scores


def evaluate_at(candidate_sets, scores, cutoff, max_distance=3.0):
    counts = [image_counts(c["components"], s >= cutoff, max_distance)
              for c, s in zip(candidate_sets, scores)]
    return summarize_counts(counts)
