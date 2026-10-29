"""One-time evaluation of the final configuration on the held-out TEST split.

Run once, manually, at the very end:
    python final_test.py

Loads outputs/final_config.json (candidate method/threshold, rejector,
model paths, cutoff chosen on val), evaluates on test, and prints:
  - the operating point (IoU, nIoU, Pd, Pd_overlap, Fa) at the val-chosen cutoff,
  - the Pd-vs-Fa sweep over cutoffs with Fa interpolated at Pd 0.95/0.90/0.85,
  - the baseline (local contrast, window 15) sweep on the same split, for the
    10x comparison.
Results are saved to outputs/metrics/final_<split>_*.csv.

`--split val` reproduces the val numbers (a sanity check that never touches test).
"""

from pathlib import Path
import argparse

import numpy as np

from run_sweep import print_rows, sweep, write_rows
from src.curves import curve_summary, format_fa
from src.data import load_split
from src.methods import GRAY_GRID
from src.pipeline import evaluate_at, load_config, score_candidates
from src.rejector import cutoff_grid


KEYS = ("IoU", "nIoU", "Pd", "Pd_overlap", "Fa_x1e6", "detected", "targets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="outputs/final_config.json")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    args = parser.parse_args()

    config = load_config(args.config)
    samples = load_split(args.split, allow_test=args.split == "test")
    print(f"Split: {args.split}  images: {len(samples)}")
    print(f"Config: {config['candidate_method']} > {config['candidate_threshold']}, "
          f"rejector {config['rejector']}, cutoff {config['cutoff']}\n")

    candidate_sets, scores = score_candidates(samples, config)

    result = evaluate_at(candidate_sets, scores, config["cutoff"])
    print("Operating point (cutoff chosen on val):")
    print("  " + "  ".join(f"{k} {result[k]:.4f}" if isinstance(result[k], float)
                           else f"{k} {result[k]}" for k in KEYS))
    write_rows([{"method": "final", "threshold": config["cutoff"], **result}],
               Path(f"outputs/metrics/final_{args.split}_operating_point.csv"))

    all_scores = np.concatenate(scores) if scores else np.empty(0)
    cutoffs = np.unique(np.concatenate([cutoff_grid(all_scores), [config["cutoff"]]]))
    rows = [{"method": "final", "threshold": float(c),
             **evaluate_at(candidate_sets, scores, c)} for c in cutoffs]
    print("\nPd-vs-Fa sweep over cutoffs (every 10th row):")
    print_rows(rows[::10], summary=False)
    write_rows(rows, Path(f"outputs/metrics/final_{args.split}_sweep.csv"))

    print("\nBaseline (local contrast, window 15) on the same split:")
    baseline_rows = sweep("baseline", samples, GRAY_GRID)
    print_rows(baseline_rows)
    write_rows(baseline_rows, Path(f"outputs/metrics/final_{args.split}_baseline_sweep.csv"))

    final, base = curve_summary(rows), curve_summary(baseline_rows)
    print("\nSummary (Fa x1e-6 interpolated at Pd):")
    print(f"{'':10s} {'Fa@0.95':>12} {'Fa@0.90':>12} {'Fa@0.85':>12} {'best nIoU':>10}")
    for label, s in (("final", final), ("baseline", base)):
        print(f"{label:10s} " + " ".join(f"{format_fa(s[k]):>12}" for k in
              ("Fa@0.95", "Fa@0.90", "Fa@0.85")) + f" {s['best_nIoU']:>10.3f}")
    if not np.isnan(final["Fa@0.95"]) and not np.isnan(base["Fa@0.95"]):
        print(f"Fa reduction at Pd 0.95: {base['Fa@0.95'] / max(final['Fa@0.95'], 1e-9):.1f}x "
              f"(success criterion: >= 10x and final Fa <= ~480)")


if __name__ == "__main__":
    main()
