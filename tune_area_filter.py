"""Grid search of a component area filter on top of a candidate method (val).

For each (min_area, max_area) pair, sweeps the method's thresholds and
reports Fa at Pd 0.95/0.90/0.85. Writes outputs/metrics/area_filter_grid_<split>.csv.
The chosen pair is then run with run_sweep.py --min-area/--max-area.
"""

from multiprocessing import Pool
from pathlib import Path
import argparse
import csv
import itertools

from src.components import extract_components, image_counts, summarize_counts
from src.curves import curve_summary
from src.data import DEV_SPLITS, load_split
from src.methods import METHODS, score_map


OUTPUT_DIR = Path("outputs/metrics")
MIN_AREAS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
MAX_AREAS = [None, 300, 150, 100, 70, 50, 35, 25]


def _image_job(job):
    method, image, mask, thresholds, filters = job
    scores = score_map(method, image)
    result = {}
    for t_index, threshold in enumerate(thresholds):
        components = extract_components(scores > threshold, mask)
        areas = components["areas"]
        for min_area, max_area in filters:
            keep = areas >= min_area
            if max_area is not None:
                keep &= areas <= max_area
            result[(min_area, max_area, t_index)] = image_counts(components, keep)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(METHODS), required=True)
    parser.add_argument("--split", choices=DEV_SPLITS, default="val")
    args = parser.parse_args()

    thresholds = METHODS[args.method][1]
    filters = list(itertools.product(MIN_AREAS, MAX_AREAS))
    samples = load_split(args.split)

    jobs = [(args.method, image, mask, thresholds, filters) for _, image, mask in samples]
    with Pool() as pool:
        per_image = pool.map(_image_job, jobs, chunksize=2)

    rows = []
    for min_area, max_area in filters:
        sweep_rows = [
            summarize_counts([counts[(min_area, max_area, t)] for counts in per_image])
            for t in range(len(thresholds))
        ]
        rows.append({"min_area": min_area, "max_area": max_area or "",
                     **curve_summary(sweep_rows)})

    path = OUTPUT_DIR / f"area_filter_grid_{args.method}_{args.split}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def key(row):
        fa95 = row["Fa@0.95"]
        return (fa95 != fa95, fa95, row["Fa@0.90"])  # NaN (not reached) last

    print(f"{'min':>4} {'max':>5} {'Fa@0.95':>9} {'Fa@0.90':>9} {'Fa@0.85':>9} {'nIoU':>6}")
    for row in sorted(rows, key=key)[:15]:
        print(f"{row['min_area']:>4} {str(row['max_area']):>5} {row['Fa@0.95']:>9.1f} "
              f"{row['Fa@0.90']:>9.1f} {row['Fa@0.85']:>9.1f} {row['best_nIoU']:>6.3f}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
