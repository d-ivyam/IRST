"""Choose the final configuration and cutoff on val; write outputs/final_config.json.

Run 16 = mean of GBM and CNN-with-features probabilities (written here).

Cutoff rule (val only): the lowest val Fa with Pd >= 0.96, i.e. a one-target
margin above Pd 0.95 (1 target = 0.9 Pd points on val). The plain
"lowest Fa with Pd >= 0.95" point always sits at the edge where losing one more
target drops Pd below 0.95. Among the cutoffs that give that lowest Fa, the
middle one is taken.
"""

from pathlib import Path
import json

import numpy as np

from run_sweep import write_rows
from src.curves import curve_summary
from src.data import load_split
from src.pipeline import score_candidates
from src.rejector import cutoff_grid, cutoff_sweep


CONFIG_PATH = Path("outputs/final_config.json")
RESULTS_PATH = Path("outputs/metrics/results_16_gbm_cnn_features_val.csv")
PD_WITH_MARGIN = 0.96

CONFIG = {
    "candidate_method": "multiscale_ring",
    "candidate_threshold": 2.0,
    "rejector": "gbm_cnn_mean",
    "gbm_model": "src/models/gbm_multiscale_ring.json",
    "cnn_model": "src/models/tiny_cnn_features.npz",
    "match_distance": 3.0,
}


def choose_cutoff(rows, pd_min=PD_WITH_MARGIN):
    eligible = [r for r in rows if r["Pd"] >= pd_min]
    best_fa = min(r["Fa_x1e6"] for r in eligible)
    tied = sorted(r["threshold"] for r in eligible if r["Fa_x1e6"] == best_fa)
    return tied[len(tied) // 2], tied


def main():
    sets, scores = score_candidates(load_split("val"), CONFIG)
    rows = cutoff_sweep(sets, scores, cutoff_grid(np.concatenate(scores)), "gbm_cnn_features")
    write_rows(rows, RESULTS_PATH)

    cutoff, tied = choose_cutoff(rows)
    chosen = next(r for r in rows if r["threshold"] == cutoff)
    summary = curve_summary(rows)

    config = dict(CONFIG, cutoff=round(float(cutoff), 6), selection={
        "rule": f"lowest val Fa with Pd >= {PD_WITH_MARGIN}, middle of tied cutoffs",
        "tied_cutoff_range": [float(tied[0]), float(tied[-1])],
        "val_operating_point": {k: chosen[k] for k in (
            "IoU", "nIoU", "Pd", "Pd_overlap", "Fa_x1e6", "detected", "targets")},
        "val_curve": summary,
    })
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Val curve:", {k: round(v, 2) for k, v in summary.items()})
    print(f"Cutoff {cutoff:.4f} (tied range {tied[0]:.4f}-{tied[-1]:.4f}):",
          {k: chosen[k] for k in ("Pd", "Pd_overlap", "Fa_x1e6", "IoU", "nIoU", "detected")})
    print(f"Saved: {CONFIG_PATH}, {RESULTS_PATH}")


if __name__ == "__main__":
    main()
