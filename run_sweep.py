"""Threshold sweep for a candidate-stage method on a development split.

Example:
    python run_sweep.py --method ring_contrast --split val --run 04

Writes outputs/metrics/results_<run>_<name>_<split>.csv. Only train and val
are accepted; the test split is reserved for final_test.py.
"""

from multiprocessing import Pool
from pathlib import Path
import argparse
import csv

import numpy as np

from src.components import extract_components, image_counts, summarize_counts
from src.curves import curve_summary, format_fa
from src.data import DEV_SPLITS, load_split
from src.methods import METHODS, score_map


OUTPUT_DIR = Path("outputs/metrics")
MATCH_DISTANCE = 3.0


def area_keep(components, min_area, max_area):
    areas = components["areas"]
    keep = areas >= min_area
    if max_area is not None:
        keep &= areas <= max_area
    return keep


def _image_job(job):
    method, image, mask, thresholds, min_area, max_area = job
    scores = score_map(method, image)
    counts = []
    for threshold in thresholds:
        components = extract_components(scores > threshold, mask)
        keep = area_keep(components, min_area, max_area)
        counts.append(image_counts(components, keep, MATCH_DISTANCE))
    return counts


def sweep(method, samples, thresholds, min_area=1, max_area=None, workers=None):
    """Return one metrics row per threshold (pooled over samples)."""
    jobs = [(method, image, mask, thresholds, min_area, max_area)
            for _, image, mask in samples]
    with Pool(workers) as pool:
        per_image = pool.map(_image_job, jobs, chunksize=4)

    rows = []
    for t_index, threshold in enumerate(thresholds):
        result = summarize_counts([counts[t_index] for counts in per_image])
        rows.append({"method": method, "threshold": threshold, **result})
    return rows


def write_rows(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows, summary=True):
    """Print a sweep table; summary=False for subsampled rows."""
    header = (f"{'thr':>6} {'IoU':>7} {'nIoU':>7} {'Pd':>7} {'Pd_ovl':>7} "
              f"{'Fa(x1e-6)':>11}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['threshold']:>6.4g} {row['IoU']:>7.4f} {row['nIoU']:>7.4f} "
              f"{row['Pd']:>7.4f} {row['Pd_overlap']:>7.4f} "
              f"{row['Fa_x1e6']:>11.1f}")
    if summary:
        values = curve_summary(rows)
        print("  ".join(f"{k} {format_fa(v)}" if k.startswith("Fa") else f"{k} {v:.4f}"
                        for k, v in values.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(METHODS), required=True)
    parser.add_argument("--split", choices=DEV_SPLITS, required=True)
    parser.add_argument("--run", required=True, help="two-digit run number")
    parser.add_argument("--name", help="results file name (default: method)")
    parser.add_argument("--thresholds", type=float, nargs="+")
    parser.add_argument("--min-area", type=int, default=1)
    parser.add_argument("--max-area", type=int)
    args = parser.parse_args()

    thresholds = args.thresholds or METHODS[args.method][1]
    samples = load_split(args.split)
    print(f"Method: {args.method}  split: {args.split}  images: {len(samples)}  "
          f"area: [{args.min_area}, {args.max_area}]")

    rows = sweep(args.method, samples, thresholds, args.min_area, args.max_area)
    print_rows(rows)

    name = args.name or args.method
    path = OUTPUT_DIR / f"results_{args.run}_{name}_{args.split}.csv"
    write_rows(rows, path)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
